use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::binary_heap::PeekMut;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::Range;

use memmap2::Mmap;

use super::MergeFunction;
use crate::Result;

/// The number of bytes a [`Sorter`] buffers in memory before writing a run on disk.
const DUMP_THRESHOLD: usize = 10 * 1024 * 1024;

/// Writes `(key, value)` entries into a temporary file, grouped in runs.
///
/// The caller is responsible for inserting the entries of a run in key order.
pub struct RunWriter {
    file: BufWriter<File>,
    written: usize,
    run_start: usize,
    runs: Vec<Range<usize>>,
}

impl RunWriter {
    pub fn new() -> io::Result<RunWriter> {
        let file = BufWriter::new(tempfile::tempfile()?);
        Ok(RunWriter { file, written: 0, run_start: 0, runs: Vec::new() })
    }

    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> io::Result<()> {
        let too_long = || io::Error::new(io::ErrorKind::InvalidInput, "entry too long");
        let key_len: u32 = key.len().try_into().map_err(|_| too_long())?;
        let value_len: u32 = value.len().try_into().map_err(|_| too_long())?;
        self.file.write_all(&key_len.to_le_bytes())?;
        self.file.write_all(&value_len.to_le_bytes())?;
        self.file.write_all(key)?;
        self.file.write_all(value)?;
        self.written += 8 + key.len() + value.len();
        Ok(())
    }

    /// Ends the current run, the next inserted entries start a new one.
    pub fn finish_run(&mut self) {
        if self.run_start != self.written {
            self.runs.push(self.run_start..self.written);
            self.run_start = self.written;
        }
    }

    pub fn into_runs(mut self) -> io::Result<Runs> {
        self.finish_run();
        let file = self.file.into_inner().map_err(io::IntoInnerError::into_error)?;
        // An empty file cannot be memory mapped.
        let mmap = if self.runs.is_empty() { None } else { Some(unsafe { Mmap::map(&file)? }) };
        Ok(Runs { mmap, runs: self.runs })
    }
}

/// Runs of entries stored in a memory-mapped temporary file.
#[derive(Default)]
pub struct Runs {
    mmap: Option<Mmap>,
    runs: Vec<Range<usize>>,
}

impl Runs {
    pub fn cursors(&self) -> impl Iterator<Item = RunCursor<'_>> {
        let data = self.mmap.as_deref().unwrap_or(&[]);
        self.runs.iter().map(move |range| RunCursor { data: &data[range.clone()], current: None })
    }
}

/// A cursor over the entries of one run.
pub struct RunCursor<'a> {
    data: &'a [u8],
    current: Option<(&'a [u8], &'a [u8])>,
}

impl<'a> RunCursor<'a> {
    pub fn current(&self) -> Option<(&'a [u8], &'a [u8])> {
        self.current
    }

    pub fn move_on_next(&mut self) -> Option<(&'a [u8], &'a [u8])> {
        self.current = if self.data.is_empty() {
            None
        } else {
            let (key_len, rest) = self.data.split_at(4);
            let (value_len, rest) = rest.split_at(4);
            let key_len = u32::from_le_bytes(key_len.try_into().unwrap()) as usize;
            let value_len = u32::from_le_bytes(value_len.try_into().unwrap()) as usize;
            let (key, rest) = rest.split_at(key_len);
            let (value, rest) = rest.split_at(value_len);
            self.data = rest;
            Some((key, value))
        };
        self.current
    }
}

/// Buffers entries in memory and writes them on disk as sorted runs.
///
/// Inside a run, the values of the entries sharing the same key are merged with `MF`.
pub struct Sorter<MF> {
    merge: MF,
    data: Vec<u8>,
    /// The `(start, key_len, value_len)` of every entry in `data`.
    entries: Vec<(usize, usize, usize)>,
    /// Created when the first run is written, so that small sorters never touch the disk.
    writer: Option<RunWriter>,
}

impl<MF: MergeFunction> Sorter<MF> {
    pub fn new(merge: MF) -> Sorter<MF> {
        Sorter { merge, data: Vec::new(), entries: Vec::new(), writer: None }
    }

    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        if !self.entries.is_empty() && self.data.len() + key.len() + value.len() > DUMP_THRESHOLD {
            self.write_run()?;
        }
        self.entries.push((self.data.len(), key.len(), value.len()));
        self.data.extend_from_slice(key);
        self.data.extend_from_slice(value);
        Ok(())
    }

    fn write_run(&mut self) -> Result<()> {
        let Sorter { merge, data, entries, writer } = self;
        let key = |&(start, key_len, _): &(usize, usize, usize)| &data[start..start + key_len];
        let value = |&(start, key_len, value_len): &(usize, usize, usize)| {
            &data[start + key_len..start + key_len + value_len]
        };
        let writer = match writer {
            Some(writer) => writer,
            None => writer.insert(RunWriter::new()?),
        };

        entries.sort_unstable_by_key(key);
        let mut values = Vec::new();
        for group in entries.chunk_by(|a, b| key(a) == key(b)) {
            let merged = match group {
                [entry] => Cow::Borrowed(value(entry)),
                _ => {
                    values.clear();
                    values.extend(group.iter().map(value).map(Cow::Borrowed));
                    merge.merge(key(&group[0]), &values)?
                }
            };
            writer.insert(key(&group[0]), &merged)?;
        }
        writer.finish_run();

        data.clear();
        entries.clear();
        Ok(())
    }

    pub fn into_runs(mut self) -> Result<Runs> {
        if !self.entries.is_empty() {
            self.write_run()?;
        }
        match self.writer {
            Some(writer) => writer.into_runs().map_err(Into::into),
            None => Ok(Runs::default()),
        }
    }
}

/// Iterates in key order over the entries of several sorted runs,
/// merging the values of the entries sharing the same key with `MF`.
pub struct MergerIter<'a, MF> {
    merge: MF,
    heap: BinaryHeap<HeapEntry<'a>>,
    values: Vec<Cow<'a, [u8]>>,
}

impl<'a, MF: MergeFunction> MergerIter<'a, MF> {
    pub fn new(cursors: impl IntoIterator<Item = RunCursor<'a>>, merge: MF) -> Self {
        let heap = cursors
            .into_iter()
            .map(|mut cursor| {
                cursor.move_on_next();
                HeapEntry(cursor)
            })
            .filter(|entry| entry.0.current().is_some())
            .collect();
        MergerIter { merge, heap, values: Vec::new() }
    }
}

impl<'a, MF: MergeFunction> Iterator for MergerIter<'a, MF> {
    type Item = Result<(&'a [u8], Cow<'a, [u8]>)>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut first = self.heap.pop()?;
        let (key, value) = first.0.current()?;
        self.values.clear();
        self.values.push(Cow::Borrowed(value));

        while let Some(mut entry) = self.heap.peek_mut() {
            match entry.0.current() {
                Some((other_key, value)) if other_key == key => {
                    self.values.push(Cow::Borrowed(value));
                    if entry.0.move_on_next().is_none() {
                        PeekMut::pop(entry);
                    }
                }
                _ => break,
            }
        }

        if first.0.move_on_next().is_some() {
            self.heap.push(first);
        }

        let value = match self.values.as_slice() {
            [_] => self.values.pop().unwrap(),
            _ => match self.merge.merge(key, &self.values) {
                Ok(value) => value,
                Err(error) => return Some(Err(error)),
            },
        };
        Some(Ok((key, value)))
    }
}

/// Orders the cursors by their current key, smallest first.
struct HeapEntry<'a>(RunCursor<'a>);

impl Ord for HeapEntry<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        let key = |entry: &Self| entry.0.current().map(|(key, _)| key);
        key(other).cmp(&key(self))
    }
}

impl PartialOrd for HeapEntry<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapEntry<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    struct Concat;

    impl MergeFunction for Concat {
        fn merge<'a>(&self, _key: &[u8], values: &[Cow<'a, [u8]>]) -> Result<Cow<'a, [u8]>> {
            // Sorted, as the order of the values of a key is not defined.
            let mut merged = values.concat();
            merged.sort_unstable();
            Ok(Cow::Owned(merged))
        }
    }

    #[test]
    fn sort_and_merge_runs() {
        let mut sorter = Sorter::new(Concat);
        for (key, value) in [(b"b", b"1"), (b"a", b"2"), (b"b", b"3"), (b"c", b"4"), (b"a", b"5")] {
            sorter.insert(key, value).unwrap();
        }
        let mut other = RunWriter::new().unwrap();
        other.insert(b"a", b"6").unwrap();
        other.insert(b"d", b"7").unwrap();
        other.finish_run();
        other.insert(b"b", b"8").unwrap();

        let (runs, other) = (sorter.into_runs().unwrap(), other.into_runs().unwrap());
        assert_eq!(runs.cursors().count(), 1);
        assert_eq!(other.cursors().count(), 2);

        let cursors = runs.cursors().chain(other.cursors());
        let merged: Vec<_> = MergerIter::new(cursors, Concat)
            .map(|result| result.map(|(k, v)| (k.to_vec(), v.into_owned())))
            .collect::<Result<_>>()
            .unwrap();
        let expected = [(b"a", b"256".as_slice()), (b"b", b"138"), (b"c", b"4"), (b"d", b"7")];
        let expected: Vec<_> = expected.map(|(k, v)| (k.to_vec(), v.to_vec())).to_vec();
        assert_eq!(merged, expected);
    }
}
