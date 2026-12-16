use std::io::{self, Read, Seek, SeekFrom};

use obkv::KvReader;

use super::{DocumentsBatchIndex, Error, DOCUMENTS_BATCH_INDEX_KEY};
use crate::FieldId;

/// The `DocumentsBatchReader` reads the update files written by Meilisearch before v1.12.
///
/// The documents are returned in the form of `obkv::Reader` where each field is identified with a
/// `FieldId`. The mapping between the field ids and the field names is done thanks to the index.
pub struct DocumentsBatchReader<R> {
    reader: GrenadReader<R>,
    fields_index: DocumentsBatchIndex,
}

impl<R: Read + Seek> DocumentsBatchReader<R> {
    /// Construct a `DocumentsReader` from a reader.
    ///
    /// It first retrieves the index, then moves to the first document. Use the `into_cursor`
    /// method to iterator over the documents, from the first to the last.
    #[tracing::instrument(level = "trace", skip_all, target = "indexing::documents")]
    pub fn from_reader(reader: R) -> Result<Self, Error> {
        let mut reader = GrenadReader::new(reader)?;

        // The fields index is stored under the last key of the file.
        let mut fields_index = None;
        while let Some((key, value)) = reader.next()? {
            if key == DOCUMENTS_BATCH_INDEX_KEY {
                fields_index = Some(serde_json::from_slice(value).map_err(Error::Serialize)?);
            }
        }
        let fields_index = fields_index.ok_or(Error::InvalidDocumentFormat)?;
        reader.rewind()?;

        Ok(DocumentsBatchReader { reader, fields_index })
    }

    /// This method returns a forward cursor over the documents.
    pub fn into_cursor_and_fields_index(self) -> (DocumentsBatchCursor<R>, DocumentsBatchIndex) {
        let DocumentsBatchReader { reader, fields_index } = self;
        (DocumentsBatchCursor { reader }, fields_index)
    }
}

/// A forward cursor over the documents in a `DocumentsBatchReader`.
pub struct DocumentsBatchCursor<R> {
    reader: GrenadReader<R>,
}

impl<R: Read + Seek> DocumentsBatchCursor<R> {
    /// Returns the next document, starting from the first one. Subsequent calls to
    /// `next_document` advance the document reader until all the documents have been read.
    pub fn next_document(&mut self) -> Result<Option<&KvReader<FieldId>>, Error> {
        match self.reader.next()? {
            Some((key, value)) if key != DOCUMENTS_BATCH_INDEX_KEY => Ok(Some(value.into())),
            _otherwise => Ok(None),
        }
    }
}

const GRENAD_MAGIC_V1: u32 = 0x76324D4C;
const GRENAD_MAGIC_V2: u32 = 0x6723D4C4;

/// A sequential reader over the entries of an uncompressed `grenad` file.
///
/// The file is a list of data blocks, followed by index blocks and a footer. A block starts with
/// its length (big endian u64) and contains `[key length][value length][key][value]` entries,
/// with the lengths encoded as varints, followed by the offsets of some keys (big endian u64)
/// and the number of those offsets (big endian u32).
struct GrenadReader<R> {
    reader: R,
    /// The offset where the data blocks end and the index blocks start.
    data_end: u64,
    position: u64,
    block: Vec<u8>,
    /// The length of the entries of the current block, without the key offsets.
    payload_len: usize,
    offset: usize,
}

impl<R: Read + Seek> GrenadReader<R> {
    fn new(mut reader: R) -> Result<Self, Error> {
        // The footer ends with the magic number and contains, in order: the offset of the index
        // blocks (u64), the compression type (u8), the number of entries (u64) and, in the
        // second version of the format, the number of index levels (u8).
        let mut magic = [0; 4];
        reader.seek(SeekFrom::End(-4))?;
        reader.read_exact(&mut magic)?;
        let footer_len = match u32::from_le_bytes(magic) {
            GRENAD_MAGIC_V1 => 17 + 4,
            GRENAD_MAGIC_V2 => 18 + 4,
            _ => return Err(Error::InvalidDocumentFormat),
        };

        let mut footer = [0; 9];
        reader.seek(SeekFrom::End(-footer_len))?;
        reader.read_exact(&mut footer)?;
        let data_end = u64::from_le_bytes(footer[..8].try_into().unwrap());
        let compression_type = footer[8];
        if compression_type != 0 {
            return Err(Error::InvalidDocumentFormat);
        }

        let mut this = GrenadReader {
            reader,
            data_end,
            position: 0,
            block: Vec::new(),
            payload_len: 0,
            offset: 0,
        };
        this.rewind()?;
        Ok(this)
    }

    fn rewind(&mut self) -> io::Result<()> {
        self.reader.rewind()?;
        self.position = 0;
        self.payload_len = 0;
        self.offset = 0;
        Ok(())
    }

    /// Reads the next data block, returns `false` when there is none left.
    fn read_block(&mut self) -> Result<bool, Error> {
        if self.position >= self.data_end {
            return Ok(false);
        }

        let mut len = [0; 8];
        self.reader.read_exact(&mut len)?;
        let len = u64::from_be_bytes(len) as usize;
        self.block.resize(len, 0);
        self.reader.read_exact(&mut self.block)?;
        self.position += 8 + len as u64;

        let offsets_count = self
            .block
            .len()
            .checked_sub(4)
            .map(|end| u32::from_be_bytes(self.block[end..].try_into().unwrap()) as usize)
            .ok_or(Error::InvalidDocumentFormat)?;
        self.payload_len =
            len.checked_sub(4 + offsets_count * 8).ok_or(Error::InvalidDocumentFormat)?;
        self.offset = 0;
        Ok(true)
    }

    fn next(&mut self) -> Result<Option<(&[u8], &[u8])>, Error> {
        if self.offset >= self.payload_len && !self.read_block()? {
            return Ok(None);
        }

        let payload = &self.block[..self.payload_len];
        let (key_len, read) = varint_decode(payload.get(self.offset..).unwrap_or(&[]))?;
        self.offset += read;
        let (value_len, read) = varint_decode(payload.get(self.offset..).unwrap_or(&[]))?;
        self.offset += read;
        let key = payload.get(self.offset..self.offset + key_len);
        self.offset += key_len;
        let value = payload.get(self.offset..self.offset + value_len);
        self.offset += value_len;
        match (key, value) {
            (Some(key), Some(value)) => Ok(Some((key, value))),
            _otherwise => Err(Error::InvalidDocumentFormat),
        }
    }
}

/// Decodes a varint, returns the value and the number of bytes read.
fn varint_decode(bytes: &[u8]) -> Result<(usize, usize), Error> {
    let mut value = 0;
    for (i, byte) in bytes.iter().take(5).enumerate() {
        value |= ((byte & 0x7f) as usize) << (7 * i);
        if byte & 0x80 == 0 {
            return Ok((value, i + 1));
        }
    }
    Err(Error::InvalidDocumentFormat)
}

#[cfg(test)]
mod test {
    use serde_json::json;

    use super::*;
    use crate::documents::obkv_to_object;

    #[test]
    fn read_update_file_written_before_v1_12() {
        // Written by `DocumentsBatchBuilder` when it was still backed by grenad.
        let bytes = include_bytes!("../../tests/assets/documents_batch_v1_11.obkv");
        let reader = DocumentsBatchReader::from_reader(io::Cursor::new(&bytes[..])).unwrap();
        let (mut cursor, index) = reader.into_cursor_and_fields_index();

        let mut documents = Vec::new();
        while let Some(document) = cursor.next_document().unwrap() {
            documents.push(obkv_to_object(document, &index).unwrap());
        }

        assert_eq!(
            serde_json::to_value(documents).unwrap(),
            json!([
                { "id": 1, "name": "kevin", "tags": ["a", "b"] },
                { "id": 2, "name": "bob", "age": 42.5, "nested": { "x": null } },
                { "id": 3 },
            ])
        );
    }
}
