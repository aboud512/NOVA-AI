//! Single-pass CRC verification for the `.nvm` reader (R-4-U1).
//!
//! The reference reader verified the payload twice: once per mandatory
//! section (`verify_section_checksums`) and once per embedded tensor
//! (`parse_tensor_directory`). The byte ranges overlap exactly: every
//! embedded tensor lies inside one mandatory section, the tensors are
//! disjoint, and their union is the section payload. This module walks
//! the bytes **once**, computes each segment's CRC32C, and derives
//! each section CRC by combining the segment CRCs with the exact
//! GF(2) algebra of `nova_ir::crc32c::crc32c_combine` — identical
//! polynomial, identical init/final XOR, identical results.
//!
//! Guarantees preserved on every acceptance path:
//!
//! * the same mandatory sections are verified, in the same order, with the
//!   same refusal priority (section errors are reported before tensor
//!   errors — the tensor comparison itself stays inside the directory
//!   parse, in directory order, exactly as before);
//! * every refusal keeps `NOVA8004` with the same message shapes;
//! * unknown optional sections are never read (unchanged);
//! * a file that fails the walkability pre-condition (tensor payload
//!   ranges overlap, or a tensor is not fully contained in one mandatory
//!   section, or a range falls outside the file) falls back **verbatim**
//!   to the previous two-pass path — identical errors, same messages.
//!
//! The walk computes only segment CRCs (one hasher update per payload
//! byte); the section CRC is derived in O(segments · 32²) time (measured
//! in tens of milliseconds). No extra model copy is created.

use nova_ir::crc32c::{RAW_CRC_INIT, crc32c, crc32c_combine, crc32c_finish, crc32c_step};

use crate::{FormatError, SectionInfo};

/// FNV-1a-64 constants — identical to the reference fingerprint path
/// (`weights_fingerprint`): same basis, same prime, same wrapping arithmetic.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// One embedded tensor payload as discovered by a bounds-only scan of the
/// `TENSORS` directory. No semantic validation happens here — every field
/// read is bounds-checked against the directory and the file length.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbeddedRange {
    /// Absolute payload offset (file bytes).
    pub offset: u64,
    /// Declared payload size in bytes.
    pub size: u64,
    /// Declared CRC32C of the payload (used by the directory parse, not here).
    #[allow(dead_code)]
    pub checksum: u32,
}

impl EmbeddedRange {
    #[inline]
    fn end(&self) -> u64 {
        self.offset + self.size
    }
}

/// Scan the `TENSORS` directory and return the payload ranges of all
/// entries, in directory order. Returns `None` when the directory is
/// malformed (a rank outside `1..=8`, a truncated entry, a declared
/// range that falls outside the file) — the caller then falls back to
/// the legacy verification path, which re-encounters the same defects
/// and reports them with the previous error codes.
///
/// Duplicated/overlapping ranges are *not* rejected here (that is a
/// semantic check performed later); the caller treats overlapping ranges
/// as unwalkable and falls back.
pub(crate) fn scan_embedded_ranges(directory: &[u8], file_len: u64) -> Option<Vec<EmbeddedRange>> {
    let mut cur = 0usize;
    let mut ranges = Vec::new();
    while cur < directory.len() {
        // name (32 bytes) — not inspected; semantics validated later.
        if cur.checked_add(32)? > directory.len() {
            return None;
        }
        cur += 32;
        // dtype u16
        cur = cur.checked_add(2)?;
        if cur > directory.len() {
            return None;
        }
        // rank u32
        if cur.checked_add(4)? > directory.len() {
            return None;
        }
        let rank = u32::from_le_bytes(directory[cur..cur + 4].try_into().ok()?) as usize;
        cur += 4;
        if rank == 0 || rank > 8 {
            return None;
        }
        let dims = rank.checked_mul(8)?; // shape u64 × rank
        let need = dims // shape
            .checked_add(4)? // layout u32
            .checked_add(dims)? // strides u64 × rank
            .checked_add(4 + 4 + 4 + 4)? // scale, zero_point, group_size, quant_flags
            .checked_add(8 + 8 + 4)?; // offset, size, checksum
        if cur.checked_add(need)? > directory.len() {
            return None;
        }
        cur += dims; // shape
        cur += 4; // layout
        cur += dims; // strides
        cur += 16; // scale, zero_point, group_size, quant_flags
        let offset = u64::from_le_bytes(directory[cur..cur + 8].try_into().ok()?);
        cur += 8;
        let size = u64::from_le_bytes(directory[cur..cur + 8].try_into().ok()?);
        cur += 8;
        let checksum = u32::from_le_bytes(directory[cur..cur + 4].try_into().ok()?);
        cur += 4;
        let end = offset.checked_add(size)?;
        if end > file_len {
            return None;
        }
        ranges.push(EmbeddedRange { offset, size, checksum });
    }
    Some(ranges)
}

/// `true` when the embedded ranges, in **directory order**, are file-offset
/// monotone (each range starts at or after the end of the previous one).
/// The FNV-1a fold hashes the payload sequence in directory order; it must
/// therefore see exactly the same byte sequence the standalone fingerprint
/// hashes. Disjointness alone is not sufficient — the order must match.
pub(crate) fn ranges_are_offset_monotone(ranges: &[EmbeddedRange]) -> bool {
    ranges.windows(2).all(|pair| pair[0].end() <= pair[1].offset)
}

/// `true` when the embedded ranges are disjoint and every range lies fully
/// within one mandatory section. The walk depends on both properties; when
/// either fails, the caller uses the legacy two-pass path.
pub(crate) fn ranges_are_walkable(
    ranges: &[EmbeddedRange],
    mandatory: &[SectionInfo],
    file_len: u64,
) -> bool {
    let mut sorted: Vec<&EmbeddedRange> = ranges.iter().collect();
    sorted.sort_by_key(|r| r.offset);
    let mut prev_end = 0u64;
    for r in &sorted {
        if r.offset < prev_end {
            return false; // overlapping payloads
        }
        let Some(end) = r.offset.checked_add(r.size) else {
            return false;
        };
        if end > file_len {
            return false;
        }
        prev_end = end;
    }
    for r in ranges {
        let Some(end) = r.offset.checked_add(r.size) else {
            return false;
        };
        let covered = mandatory.iter().any(|s| r.offset >= s.offset && end <= s.offset + s.size);
        if !covered {
            return false; // payload outside every mandatory section
        }
    }
    true
}

/// Verified mandatory sections must be reported in table order. This
/// helper produces, per mandatory section, the segment list: leading gap,
/// tensor payloads (in offset order) and inter/trailing gaps.
struct SectionPlan {
    /// The mandatory section (index into `mandatory`).
    index: usize,
    /// Segments in offset order: `(offset, size, directory index if a tensor)`.
    segments: Vec<(u64, u64, Option<usize>)>,
}

fn plan_section(
    mandatory: &[SectionInfo],
    ranges: &[EmbeddedRange],
    index: usize,
) -> SectionPlan {
    let section = &mandatory[index];
    let mut segments: Vec<(u64, u64, Option<usize>)> = Vec::new();
    let mut cursor = section.offset;
    let section_end = section.offset + section.size;
    // tensors of this section, in offset order (directory order retained via index)
    let mut members: Vec<(usize, &EmbeddedRange)> = ranges
        .iter()
        .enumerate()
        .filter(|(_, r)| r.offset >= section.offset && r.end() <= section_end)
        .collect();
    members.sort_by_key(|(_, r)| r.offset);
    for (dir_index, r) in members {
        if r.offset > cursor {
            segments.push((cursor, r.offset - cursor, None)); // gap
        }
        segments.push((r.offset, r.size, Some(dir_index))); // tensor
        cursor = r.end();
    }
    if cursor < section_end {
        segments.push((cursor, section_end - cursor, None)); // trailing gap
    }
    SectionPlan { index, segments }
}

/// Walk the mandatory sections once, computing every segment CRC, and
/// verify each section against its declared checksum — **in table order,
/// with the exact refusal message used by the previous two-pass path**.
/// Returns the per-tensor CRC32C values in directory order for the
/// directory parse to compare (at the same position, with the same
/// message, as before).
///
/// Preconditions (checked by the caller): `ranges` are the embedded-tensor
/// payloads in directory order; they are disjoint, fully contained in the
/// mandatory sections, every range is inside the file, **and** the directory
/// order is file-offset monotone (the FNV fold requires it — the caller
/// falls back to the legacy path otherwise).
///
/// Returns the per-tensor CRC32C values in directory order plus the
/// continuous FNV-1a-64 hash of the payload sequence (identical to
/// `weights_fingerprint` when and only when the order precondition holds).
///
/// **Contract:** the FNV value is meaningful only under the precondition.
/// The caller in `from_bytes` enforces it (via `ranges_are_offset_monotone`)
/// before invoking this function; `debug_assert!` guards it in tests.
pub(crate) fn fused_verify_embedded(
    file: &[u8],
    mandatory: &[SectionInfo],
    ranges: &[EmbeddedRange],
) -> Result<(Vec<u32>, u64), FormatError> {
    debug_assert!(
        ranges_are_offset_monotone(ranges),
        "fused_verify_embedded requires directory order == file-offset order (the caller falls back to the legacy path otherwise)"
    );
    // ---- Phase 1: one walk over all embedded-tensor payload bytes, in
    // file-offset order (== directory order; the caller guarantees it via
    // the fold precondition). Feeds the per-tensor CRC state *and* the
    // single continuous FNV-1a state — the bytes are read exactly once.
    // Gap bytes are hashed one-shot in Phase 2, never fed to either state.
    let mut tensor_crc: Vec<u32> = vec![0; ranges.len()];
    let mut fnv: u64 = FNV_OFFSET_BASIS;
    let mut tensors: Vec<usize> = (0..ranges.len()).collect();
    tensors.sort_by_key(|&i| ranges[i].offset);
    let plans: Vec<SectionPlan> = (0..mandatory.len())
        .map(|index| plan_section(mandatory, ranges, index))
        .collect();
    for &dir_index in &tensors {
        let range = &ranges[dir_index];
        let payload = &file[range.offset as usize..(range.offset + range.size) as usize];
        let mut crc = RAW_CRC_INIT;
        for &byte in payload {
            crc = crc32c_step(crc, byte);
            fnv ^= u64::from(byte);
            fnv = fnv.wrapping_mul(FNV_PRIME);
        }
        tensor_crc[dir_index] = crc32c_finish(crc);
    }

    // ---- Phase 2: per section, combine segments in offset order and
    // compare with the declared checksum — table order, first mismatch
    // reported, same message as the previous implementation.
    for plan in &plans {
        let section = &mandatory[plan.index];
        let mut running: Option<u32> = None;
        for (offset, size, dir_index) in plan.segments.iter() {
            let segment_crc = match dir_index {
                Some(dir_index) => tensor_crc[*dir_index],
                None => crc32c(&file[*offset as usize..(*offset + *size) as usize]),
            };
            running = Some(match running {
                None => segment_crc,
                Some(acc) => crc32c_combine(acc, segment_crc, *size),
            });
        }
        let computed = running.unwrap_or(0); // a section always carries ≥ 1 byte or 0 elements; an empty section hashes to 0x0000_0000
        if computed != section.checksum {
            return Err(FormatError::new(
                "NOVA8004",
                format!(
                    "section {:?} checksum mismatch (declared {:#010x}, computed {:#010x})",
                    section.name, section.checksum, computed
                ),
            ));
        }
    }

    Ok((tensor_crc, fnv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SectionInfo;

    fn section(name: &str, offset: u64, size: u64, checksum: u32) -> SectionInfo {
        SectionInfo { name: name.to_string(), offset, size, checksum, flags: 0 }
    }

    /// Build a synthetic container image: HEADER || WEIGHTS || TENSORS layout.
    /// Returns (file_bytes, mandatory_sections, embedded_ranges_in_directory_order).
    fn synthetic_container() -> (Vec<u8>, Vec<SectionInfo>, Vec<EmbeddedRange>) {
        let weights_off: u64 = 64;
        let mut file = vec![0u8; 8 * 1024];
        // WEIGHTS layout: [tensor A: 100 B][gap: 24 B][tensor B: 200 B][tensor C: 60 B]
        let a_off = weights_off;
        let a_size = 100u64;
        let gap_off = a_off + a_size;
        let gap_size = 24u64;
        let b_off = gap_off + gap_size;
        let b_size = 200u64;
        let c_off = b_off + b_size;
        let c_size = 60u64;
        let weights_size = (c_off + c_size) - weights_off;
        // deterministic bytes
        for (i, byte) in file.iter_mut().enumerate() {
            *byte = ((i as u32).wrapping_mul(2654435761) >> 7) as u8;
        }
        for i in 0..(weights_size as usize) {
            file[weights_off as usize + i] = (i as u8).wrapping_mul(31) ^ 0x5a;
        }
        let a_crc = crc32c(&file[a_off as usize..(a_off + a_size) as usize]);
        let b_crc = crc32c(&file[b_off as usize..(b_off + b_size) as usize]);
        let c_crc = crc32c(&file[c_off as usize..(c_off + c_size) as usize]);
        let weights_crc = crc32c(&file[weights_off as usize..(weights_off + weights_size) as usize]);
        let tensors = vec![
            EmbeddedRange { offset: a_off, size: a_size, checksum: a_crc },
            EmbeddedRange { offset: b_off, size: b_size, checksum: b_crc },
            EmbeddedRange { offset: c_off, size: c_size, checksum: c_crc },
        ];
        let mandatory = vec![
            section("WEIGHTS", weights_off, weights_size, weights_crc),
        ];
        (file, mandatory, tensors)
    }

    #[test]
    fn fused_verify_matches_direct_crc_on_every_section() {
        let (file, mandatory, ranges) = synthetic_container();
        let (crcs, _fnv) = fused_verify_embedded(&file, &mandatory, &ranges).expect("must verify");
        assert_eq!(crcs.len(), 3);
        for (i, range) in ranges.iter().enumerate() {
            assert_eq!(crcs[i], crc32c(&file[range.offset as usize..(range.offset + range.size) as usize]));
        }
    }

    #[test]
    fn fused_verify_derives_section_crc_that_matches_direct_computation() {
        let (file, mandatory, ranges) = synthetic_container();
        fused_verify_embedded(&file, &mandatory, &ranges).expect("must verify");
        let direct = crc32c(&file[mandatory[0].offset as usize..(mandatory[0].offset + mandatory[0].size) as usize]);
        assert_eq!(direct, mandatory[0].checksum);
    }

    #[test]
    fn fused_verify_rejects_non_monotone_order_in_debug_builds() {
        let (file, mandatory, ranges) = synthetic_container();
        // [C, A, B] violates the fold's precondition; in debug builds the
        // contract is enforced by debug_assert (in release, the caller in
        // `from_bytes` gates before calling — see ranges_are_offset_monotone).
        let shuffled = vec![ranges[2], ranges[0], ranges[1]];
        let result = std::panic::catch_unwind(|| {
            let _ = fused_verify_embedded(&file, &mandatory, &shuffled);
        });
        assert!(result.is_err(), "non-monotone order must trip the fold's contract");
    }

    #[test]
    fn empty_section_hashes_to_zero_like_the_reference() {
        let mandatory = vec![section("META", 0, 0, 0x0000_0000)];
        let ranges: Vec<EmbeddedRange> = Vec::new();
        fused_verify_embedded(&[0u8; 4], &mandatory, &ranges).expect("empty section must verify as 0");
    }

    #[test]
    fn corrupt_section_byte_refuses_with_section_message_and_code() {
        let (mut file, mandatory, ranges) = synthetic_container();
        // corrupt one byte inside the gap (not covered by any tensor)
        let gap_off = ranges[0].offset + ranges[0].size;
        file[gap_off as usize] ^= 0x40;
        let err = fused_verify_embedded(&file, &mandatory, &ranges).expect_err("must refuse");
        assert_eq!(err.code, "NOVA8004");
        assert!(err.message.contains("section"));
        assert!(err.message.contains("\"WEIGHTS\""));
    }

    #[test]
    fn corrupt_tensor_byte_refuses_with_section_message_first() {
        let (mut file, mandatory, ranges) = synthetic_container();
        // corrupt one byte inside tensor B — combined section CRC fails first,
        // exactly as the previous two-pass verifier reported it.
        let inside = ranges[1].offset + 17;
        file[inside as usize] ^= 0x01;
        let err = fused_verify_embedded(&file, &mandatory, &ranges).expect_err("must refuse");
        assert_eq!(err.code, "NOVA8004");
        assert!(err.message.contains("section"));
    }

    #[test]
    fn walkable_rejects_overlap_and_escape_and_foreign_payload() {
        let (_, mandatory, ranges) = synthetic_container();
        assert!(ranges_are_walkable(&ranges, &mandatory, 8 * 1024));
        // overlap: move tensor C to overlap B
        let mut overlapping = ranges.clone();
        overlapping[2] = EmbeddedRange { offset: ranges[1].offset + 1, size: 10, checksum: 0 };
        assert!(!ranges_are_walkable(&overlapping, &mandatory, 8 * 1024));
        // escape: size extends outside the file
        let mut escaping = ranges.clone();
        escaping[0] = EmbeddedRange { offset: ranges[0].offset, size: 8 * 1024, checksum: 0 };
        assert!(!ranges_are_walkable(&escaping, &mandatory, 8 * 1024));
        // foreign: tensor outside every mandatory section
        let outside = vec![EmbeddedRange { offset: 0x2000, size: 4, checksum: 0 }];
        assert!(!ranges_are_walkable(&outside, &mandatory, 8 * 1024));
    }

    #[test]
    fn scan_embedded_ranges_round_trips_a_well_formed_directory() {
        let (file, mandatory, ranges) = synthetic_container();
        // rebuild a directory by hand: name(32) dtype(2) rank(4) shape(8*rank)
        // layout(4) strides(8*rank) scale(4) zero(4) group(4) qflags(4) offset(8) size(8) crc(4)
        let mut dir = Vec::new();
        for (i, r) in ranges.iter().enumerate() {
            let name = format!("tensor.{i}");
            let mut name_field = [0u8; 32];
            name_field[..name.len()].copy_from_slice(name.as_bytes());
            dir.extend_from_slice(&name_field);
            dir.extend_from_slice(&(2u16).to_le_bytes()); // dtype f16
            dir.extend_from_slice(&(1u32).to_le_bytes()); // rank
            dir.extend_from_slice(&(r.size as u64).to_le_bytes()); // shape[0]
            dir.extend_from_slice(&(0u32).to_le_bytes()); // layout
            dir.extend_from_slice(&(1u64).to_le_bytes()); // stride[0]
            dir.extend_from_slice(&(1.0f32).to_le_bytes()); // scale
            dir.extend_from_slice(&(0.0f32).to_le_bytes()); // zero_point
            dir.extend_from_slice(&(0u32).to_le_bytes()); // group_size
            dir.extend_from_slice(&(0u32).to_le_bytes()); // quant_flags
            dir.extend_from_slice(&r.offset.to_le_bytes());
            dir.extend_from_slice(&r.size.to_le_bytes());
            dir.extend_from_slice(&r.checksum.to_le_bytes());
        }
        let _ = mandatory;
        let parsed = scan_embedded_ranges(&dir, file.len() as u64).expect("scan must succeed");
        assert_eq!(parsed.len(), ranges.len());
        for (p, r) in parsed.iter().zip(ranges.iter()) {
            assert_eq!((p.offset, p.size, p.checksum), (r.offset, r.size, r.checksum));
        }
        // truncated directory must refuse
        assert!(scan_embedded_ranges(&dir[..dir.len() - 1], file.len() as u64).is_none());
        // rank 0 must refuse
        let mut bad = dir.clone();
        bad[32 + 2..32 + 6].copy_from_slice(&0u32.to_le_bytes());
        assert!(scan_embedded_ranges(&bad, file.len() as u64).is_none());
    }

    #[test]
    fn fnv_matches_reference_when_directory_order_is_monotone() {
        let (file, mandatory, ranges) = synthetic_container();
        // Local reference of the production FNV-1a (basis, prime, wrapping).
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for range in &ranges {
            for &byte in &file[range.offset as usize..(range.offset + range.size) as usize] {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let (_crcs, fnv) = fused_verify_embedded(&file, &mandatory, &ranges).expect("must verify");
        assert_eq!(fnv, hash, "folded FNV must equal the reference fingerprint exactly");
    }

    #[test]
    fn offset_monotone_gate_matches_directory_order() {
        let (_, mandatory, ranges) = synthetic_container();
        assert!(ranges_are_offset_monotone(&ranges));
        // [C, A, B] — not monotone
        let shuffled = vec![ranges[2], ranges[0], ranges[1]];
        assert!(!ranges_are_offset_monotone(&shuffled));
        // overlap → not monotone either
        let overlapping = vec![ranges[0], EmbeddedRange { offset: ranges[0].offset + 10, size: 4, checksum: 0 }];
        assert!(!ranges_are_offset_monotone(&overlapping));
        let _ = mandatory;
    }

    #[test]
    fn gap_bytes_are_not_fed_to_fnv() {
        let (file, mandatory, ranges) = synthetic_container();
        // FNV reference over payloads only — gaps excluded by construction.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for range in &ranges {
            for &byte in &file[range.offset as usize..(range.offset + range.size) as usize] {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let (_crcs, fnv) = fused_verify_embedded(&file, &mandatory, &ranges).expect("must verify");
        assert_eq!(fnv, hash);
        // A hash over the *whole section including the gap* differs — the
        // test proves gaps are excluded.
        let mut whole: u64 = 0xcbf2_9ce4_8422_2325;
        for &byte in &file[mandatory[0].offset as usize..(mandatory[0].offset + mandatory[0].size) as usize] {
            whole ^= u64::from(byte);
            whole = whole.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_ne!(whole, fnv);
    }

    #[test]
    fn fnv_state_is_continuous_across_tensors() {
        let (file, mandatory, ranges) = synthetic_container();
        // hash(a || b || c) must equal sequential folding of separate hashers
        let sequential = {
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for range in &ranges {
                for &byte in &file[range.offset as usize..(range.offset + range.size) as usize] {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            hash
        };
        let (_crcs, fnv) = fused_verify_embedded(&file, &mandatory, &ranges).expect("must verify");
        assert_eq!(fnv, sequential);
    }
}
