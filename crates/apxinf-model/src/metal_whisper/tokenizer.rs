//! The multilingual BPE vocabulary and the special-token table around it.
//!
//! `multilingual.tiktoken` lists the 50257 base ranks, one base64 token and one
//! rank per line; the ids above that rank are the fixed special tokens and the
//! 1501 timestamp tokens, which the file does not list. Ids are not text until
//! the byte runs are joined and decoded as UTF-8, so this module reads the file
//! into the rank table, derives the special, language and suppression tables the
//! reference builds on top of it, and turns a token run back into text.
//!
//! Every table here is the reference's own, not a re-derivation: the special ids
//! are the reference's `get_encoding` block, the language order and ids are its
//! `sot_sequence` arithmetic, and the suppression set is its decode task's
//! `_get_suppress_tokens`, which is `non_speech_tokens()` plus the five prompt
//! tokens it never samples. The suppression set is computed here the way the
//! reference computes it, by the byte-pair merge over its own symbol list, so it
//! is the reference's set rather than a copy of it.
use apxinf_core::{Error, Result};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The file's own ranks: ids `0..=50256`, one base64 token each.
const N_RANKS: usize = 50_257;

/// The special block (`50257..=50364`) and the timestamp tokens above it. These
/// are what the reference's `get_encoding` derives after the file's 50257 ranks.
const EOT: u32 = 50_257;
const SOT: u32 = 50_258;
/// `<|en|>`; the 100 language tokens run dense from here.
const LANG_BASE: u32 = 50_259;
const TRANSLATE: u32 = 50_359;
const TRANSCRIBE: u32 = 50_360;
const SOT_LM: u32 = 50_361;
const SOT_PREV: u32 = 50_362;
const NO_SPEECH: u32 = 50_363;
const NO_TIMESTAMPS: u32 = 50_364;
const TIMESTAMP_BEGIN: u32 = 50_365;
/// `50365..=51865`, one `<|0.00|>` step per 0.02 s of audio.
const N_TIMESTAMPS: u32 = 1_501;
/// The last timestamp's id plus one, `51866`: the vocabulary `config::N_VOCAB`
/// admits, derived here rather than written twice.
const N_VOCAB: u32 = TIMESTAMP_BEGIN + N_TIMESTAMPS;

/// The 100 language codes in the reference's `LANGUAGES` order. The token for
/// `LANGUAGES[i]` is `LANG_BASE + i`, which is exactly how the reference's
/// `sot_sequence` picks its language token (`sot + 1 + langs.index(language)`).
const LANGUAGES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
    "ba", "jw", "su", "yue",
];

/// The reference's `non_speech_tokens` symbol set: punctuation that opens a
/// speaker tag or a non-speech annotation, the music symbols, and the
/// space-joined multi-character runs it also tries.
const SYMBOLS: &[&str] = &[
    "\"", "#", "(", ")", "*", "+", "/", ":", ";", "<", "=", ">", "@", "[", "\\", "]", "^", "_",
    "`", "{", "|", "}", "~", "「", "」", "『", "』",
    "<<", ">>", "<<<", ">>>", "--", "---", "-(", "-[", "('", "(\"", "((", "))", "(((", ")))",
    "[[", "]]", "{{", "}}", "♪♪", "♪♪♪",
];

/// Miscellaneous symbols the reference suppresses unconditionally, even when the
/// encoder splits them into more than one token (they share their first two
/// UTF-8 bytes, so the first token is the one that would start a run of them).
const MISCELLANEOUS: &[&str] = &["♩", "♪", "♫", "♬", "♭", "♮", "♯"];

/// The fixed ids the reference derives from the file's rank count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Special {
    pub eot: u32,
    pub sot: u32,
    pub translate: u32,
    pub transcribe: u32,
    pub sot_lm: u32,
    pub sot_previous: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    pub n_vocab: u32,
}

pub struct Tokenizer {
    /// The file's ranks, id to the decoded token bytes; length [`N_RANKS`].
    ranks: Vec<Vec<u8>>,
    special: Special,
    languages: Vec<(String, u32)>,
    suppressed: Vec<u32>,
    blank: Vec<u32>,
}

impl Tokenizer {
    /// Read `<dir>/multilingual.tiktoken` and derive the special and suppression
    /// tables. The model directory's file is the reference's first choice, so it
    /// is this port's only choice; a missing or malformed file fails here.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("multilingual.tiktoken");
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| Error::Other(format!("cannot read {}: {e}", path.display())))?;
        let ranks = parse_ranks(&raw)?;

        let mut by_bytes: HashMap<Vec<u8>, u32> = HashMap::with_capacity(N_RANKS);
        for (rank, bytes) in ranks.iter().enumerate() {
            by_bytes.insert(bytes.clone(), rank as u32);
        }
        // Byte-pair encoding starts from single bytes, and the reference's encoder
        // assumes every byte has a rank. Without them the merge would have nothing
        // to merge, so a file that lacks one is not one this port can encode with.
        for byte in 0..=u8::MAX {
            let key = [byte];
            if !by_bytes.contains_key(&key[..]) {
                return Err(Error::Other(format!(
                    "multilingual.tiktoken has no rank for the single byte {byte:#04x}"
                )));
            }
        }

        let special = specials();
        let languages = language_entries();

        // `_get_suppress_tokens` with the default `-1`: the non-speech set, plus
        // the tokens the prompt would otherwise be free to sample.
        let mut suppressed = non_speech(&by_bytes);
        for token in [TRANSCRIBE, TRANSLATE, SOT, SOT_PREV, SOT_LM, NO_SPEECH] {
            suppressed.insert(token);
        }
        let suppressed: Vec<u32> = suppressed.into_iter().collect();

        // `SuppressBlank` masks `encode(" ") + [eot]` at the first step.
        let blank = vec![byte_pair_encode(&by_bytes, b" ")[0], EOT];

        Ok(Tokenizer {
            ranks,
            special,
            languages,
            suppressed,
            blank,
        })
    }

    /// The ids the prompts and filters are written against.
    pub fn special(&self) -> Special {
        self.special
    }

    /// The 100 language tokens in the reference's own order, each with the
    /// language code the reference names it by.
    pub fn languages(&self) -> &[(String, u32)] {
        &self.languages
    }

    /// The ids the decode loop suppresses at every step, and the blank ids it
    /// suppresses at the first one.
    pub fn suppressed(&self) -> &[u32] {
        &self.suppressed
    }

    pub fn blank(&self) -> &[u32] {
        &self.blank
    }

    /// The text of a token run: the byte values joined and read as UTF-8. Ids at
    /// or above `<|0.00|>` are timestamp tokens and are dropped, as the reference
    /// drops them; the special block renders as its own token text. Bytes that are
    /// not valid UTF-8 decode to the replacement character, matching the
    /// reference's `errors="replace"`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id >= self.special.timestamp_begin {
                continue;
            }
            // Range-checked: below `N_RANKS` the id indexes the table, and the
            // only ids above it that reach here are the 108 special tokens.
            if (id as usize) < N_RANKS {
                bytes.extend_from_slice(&self.ranks[id as usize]);
            } else {
                bytes.extend_from_slice(&self.special_bytes(id));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The `multilingual.tiktoken` special tokens' own text, e.g. `<|en|>`. Only
    /// reached for the 108 ids in `N_RANKS..TIMESTAMP_BEGIN`.
    fn special_bytes(&self, id: u32) -> Vec<u8> {
        let text = match id {
            EOT => "<|endoftext|>".to_string(),
            SOT => "<|startoftranscript|>".to_string(),
            TRANSLATE => "<|translate|>".to_string(),
            TRANSCRIBE => "<|transcribe|>".to_string(),
            SOT_LM => "<|startoflm|>".to_string(),
            SOT_PREV => "<|startofprev|>".to_string(),
            NO_SPEECH => "<|nospeech|>".to_string(),
            NO_TIMESTAMPS => "<|notimestamps|>".to_string(),
            // The remaining ids in the block are the 100 language tokens.
            _ => format!("<|{}|>", self.languages[(id - LANG_BASE) as usize].0),
        };
        text.into_bytes()
    }

    /// The constant tables with no vocabulary: the special block and the language
    /// list do not depend on the file, so tests check them without a checkpoint.
    #[cfg(test)]
    fn without_vocab() -> Self {
        Tokenizer {
            ranks: Vec::new(),
            special: specials(),
            languages: language_entries(),
            suppressed: Vec::new(),
            blank: Vec::new(),
        }
    }
}

/// The fixed special ids, derived from the file's rank count the way the
/// reference's `get_encoding` derives them.
fn specials() -> Special {
    Special {
        eot: EOT,
        sot: SOT,
        translate: TRANSLATE,
        transcribe: TRANSCRIBE,
        sot_lm: SOT_LM,
        sot_previous: SOT_PREV,
        no_speech: NO_SPEECH,
        no_timestamps: NO_TIMESTAMPS,
        timestamp_begin: TIMESTAMP_BEGIN,
        n_vocab: N_VOCAB,
    }
}

/// The 100 `(code, token)` pairs in the reference's `LANGUAGES` order.
fn language_entries() -> Vec<(String, u32)> {
    LANGUAGES
        .iter()
        .enumerate()
        .map(|(index, code)| (code.to_string(), LANG_BASE + index as u32))
        .collect()
}

/// Read the file's dense rank table. Every rejection names its line, so a wrong
/// file says where it went wrong rather than only that it did.
fn parse_ranks(raw: &str) -> Result<Vec<Vec<u8>>> {
    let mut ranks: Vec<Vec<u8>> = vec![Vec::new(); N_RANKS];
    let mut next = 0usize;
    for (index, line) in raw.lines().enumerate() {
        let line_no = index + 1;
        let mut fields = line.split_whitespace();
        let (token, rank) = match (fields.next(), fields.next(), fields.next(), fields.next()) {
            (Some(token), Some(rank), None, None) => (token, rank),
            _ => return Err(malformed(line_no, "expected one base64 token and one rank")),
        };
        let rank: usize = rank
            .parse()
            .map_err(|_| malformed(line_no, format!("rank `{rank}` is not a number")))?;
        if rank >= N_RANKS {
            return Err(malformed(
                line_no,
                format!("rank {rank} is above {}", N_RANKS - 1),
            ));
        }
        if rank < next {
            return Err(malformed(
                line_no,
                format!("rank {rank} repeats; ranks must be 0..={} once each, in order", N_RANKS - 1),
            ));
        }
        if rank > next {
            return Err(malformed(
                line_no,
                format!("rank {rank} leaves a gap after {}", next - 1),
            ));
        }
        let bytes =
            base64_decode(token).ok_or_else(|| malformed(line_no, "token is not base64"))?;
        ranks[rank] = bytes;
        next += 1;
    }
    if next != N_RANKS {
        return Err(malformed(
            raw.lines().count() + 1,
            format!("the file lists {next} ranks, not {N_RANKS}"),
        ));
    }
    Ok(ranks)
}

/// `Error::Other` that names the offending line of `multilingual.tiktoken`.
fn malformed(line: usize, what: impl std::fmt::Display) -> Error {
    Error::Other(format!("multilingual.tiktoken line {line}: {what}"))
}

/// The reference's `non_speech_tokens`, computed by the byte-pair merge over its
/// symbol list. Sorted, because the reference's decode task sorts its set.
fn non_speech(ranks: &HashMap<Vec<u8>, u32>) -> BTreeSet<u32> {
    let mut result = BTreeSet::new();
    // The reference seeds the set with the leading hyphen and apostrophe.
    result.insert(byte_pair_encode(ranks, b" -")[0]);
    result.insert(byte_pair_encode(ranks, b" '")[0]);
    for &symbol in SYMBOLS.iter().chain(MISCELLANEOUS.iter()) {
        let always = MISCELLANEOUS.contains(&symbol);
        for prefix in ["", " "] {
            let text = format!("{prefix}{symbol}");
            let tokens = byte_pair_encode(ranks, text.as_bytes());
            if tokens.len() == 1 || always {
                result.insert(tokens[0]);
            }
        }
    }
    result
}

/// tiktoken's byte-pair merge over one already-split piece: start from the single
/// bytes and repeatedly join the adjacent pair whose merge has the lowest rank,
/// leftmost first on a tie, until no pair has a rank. It is the reference's own
/// encoder for the symbol strings, which are all single regex pieces.
fn byte_pair_encode(ranks: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Vec<u32> {
    if piece.is_empty() {
        return Vec::new();
    }
    if piece.len() == 1 {
        return vec![*ranks
            .get(piece)
            .expect("the load rejects a file without every single byte")];
    }
    let mut parts: Vec<Vec<u8>> = piece.iter().map(|&byte| vec![byte]).collect();
    loop {
        let mut pick: Option<(usize, u32)> = None;
        for index in 0..parts.len() - 1 {
            let mut merged = parts[index].clone();
            merged.extend_from_slice(&parts[index + 1]);
            if let Some(&rank) = ranks.get(merged.as_slice()) {
                if pick.map_or(true, |(_, best)| rank < best) {
                    pick = Some((index, rank));
                }
            }
        }
        let Some((index, _)) = pick else { break };
        let right = parts.remove(index + 1);
        parts[index].extend_from_slice(&right);
    }
    parts
        .iter()
        .map(|part| {
            *ranks
                .get(part.as_slice())
                .expect("a part is a single byte or a rank the merge already found")
        })
        .collect()
}

/// Standard base64 (RFC 4648) with `=` padding, the alphabet the file uses. The
/// file's last rank, `50256`, is written as a lone `=`, which the reference's
/// lenient `base64.b64decode` reads as no bytes at all, so this returns the empty
/// token for a padding-only field.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.iter().all(|&byte| byte == b'=') {
        return Some(Vec::new());
    }
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let mut values = [0u8; 4];
        let mut padding = 0usize;
        for (slot, &byte) in chunk.iter().enumerate() {
            if byte == b'=' {
                if slot < 2 {
                    return None;
                }
                padding += 1;
            } else {
                if padding > 0 {
                    return None;
                }
                values[slot] = base64_value(byte)?;
            }
        }
        out.push((u32::from(values[0]) << 2 | u32::from(values[1]) >> 4) as u8);
        if padding < 2 {
            out.push((u32::from(values[1]) << 4 | u32::from(values[2]) >> 2) as u8);
        }
        if padding == 0 {
            out.push((u32::from(values[2]) << 6 | u32::from(values[3])) as u8);
        }
    }
    Some(out)
}

fn base64_value(byte: u8) -> Option<u8> {
    Some(match byte {
        b'A'..=b'Z' => byte - b'A',
        b'a'..=b'z' => byte - b'a' + 26,
        b'0'..=b'9' => byte - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The 100 language codes as the reference lists them, copied from the facts
    /// file's `language order` line.
    const REFERENCE_LANGUAGE_ORDER: [&str; 100] = [
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
        "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
        "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
        "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
        "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
        "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
    ];

    /// The reference's suppression set, from the facts file's `suppressed list`.
    const REFERENCE_SUPPRESSED: [u32; 88] = [
        1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
        503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253,
        3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938,
        12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
        21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425,
        49870, 50254, 50258, 50359, 50360, 50361, 50362, 50363,
    ];

    /// The checkpoint directory, or nothing with a skip line when the environment
    /// does not name one. A test that reads the file gates on this.
    fn checkpoint_dir() -> Option<PathBuf> {
        match std::env::var_os("APXINF_WHISPER_CHECKPOINT") {
            Some(dir) => Some(PathBuf::from(dir)),
            None => {
                println!("APXINF_WHISPER_CHECKPOINT is unset; skipping the Whisper vocabulary check");
                None
            }
        }
    }

    #[test]
    fn the_special_table_is_the_reference_block() {
        let tokenizer = Tokenizer::without_vocab();
        let special = tokenizer.special();
        assert_eq!(special.eot, 50257);
        assert_eq!(special.sot, 50258);
        assert_eq!(special.translate, 50359);
        assert_eq!(special.transcribe, 50360);
        assert_eq!(special.sot_lm, 50361);
        assert_eq!(special.sot_previous, 50362);
        assert_eq!(special.no_speech, 50363);
        assert_eq!(special.no_timestamps, 50364);
        assert_eq!(special.timestamp_begin, 50365);
        assert_eq!(special.n_vocab, 51866);
        // The 1501 timestamp tokens fill the block above `<|notimestamps|>`.
        assert_eq!(special.n_vocab - special.timestamp_begin, 1501);
        assert_eq!(special.n_vocab - 1, 51865);
        // The vocabulary the tokenizer ends at is the one the geometry admits.
        assert_eq!(special.n_vocab as usize, crate::metal_whisper::config::N_VOCAB);
    }

    #[test]
    fn languages_follow_the_reference_order() {
        let tokenizer = Tokenizer::without_vocab();
        let languages = tokenizer.languages();
        assert_eq!(languages.len(), 100);
        assert_eq!(languages[0], ("en".to_string(), 50259));
        assert_eq!(languages[99], ("yue".to_string(), 50358));
        let codes: Vec<&str> = languages.iter().map(|(code, _)| code.as_str()).collect();
        assert_eq!(codes.as_slice(), &REFERENCE_LANGUAGE_ORDER[..]);
        for (index, (_, token)) in languages.iter().enumerate() {
            assert_eq!(*token, 50259 + index as u32);
        }
    }

    #[test]
    fn decode_renders_the_special_block_and_drops_timestamps() {
        let tokenizer = Tokenizer::without_vocab();
        assert_eq!(tokenizer.decode(&[50257]), "<|endoftext|>");
        assert_eq!(tokenizer.decode(&[50260]), "<|zh|>");
        assert_eq!(tokenizer.decode(&[50364]), "<|notimestamps|>");
        // `<|0.00|>` and above are timestamp tokens and are not text.
        assert_eq!(tokenizer.decode(&[50365, 51865]), "");
    }

    #[test]
    fn the_rank_table_holds_the_checkpoints_ranks() -> Result<()> {
        let Some(dir) = checkpoint_dir() else {
            return Ok(());
        };
        // The file is the oracle: it must list ranks 0..=50256 once each, in order.
        let raw = std::fs::read_to_string(dir.join("multilingual.tiktoken"))
            .map_err(|e| Error::Other(format!("cannot read multilingual.tiktoken: {e}")))?;
        let ranks: Vec<u32> = raw
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                line.split_whitespace()
                    .nth(1)
                    .expect("every line has a rank field")
                    .parse()
                    .expect("every rank field is a number")
            })
            .collect();
        assert_eq!(ranks.len(), 50257);
        assert_eq!(ranks.iter().copied().min(), Some(0));
        assert_eq!(ranks.iter().copied().max(), Some(50256));
        for (index, rank) in ranks.iter().enumerate() {
            assert_eq!(*rank, index as u32);
        }
        // The loader agrees with the file on the ids the reference named: rank 0 is
        // `!` and rank 220 is a single space byte.
        let tokenizer = Tokenizer::load(&dir)?;
        assert_eq!(tokenizer.decode(&[0]), "!");
        assert_eq!(tokenizer.decode(&[220]), " ");
        Ok(())
    }

    #[test]
    fn suppressed_and_blank_match_the_decode_loop() -> Result<()> {
        let Some(dir) = checkpoint_dir() else {
            return Ok(());
        };
        let tokenizer = Tokenizer::load(&dir)?;
        assert_eq!(tokenizer.suppressed(), &REFERENCE_SUPPRESSED[..]);
        assert_eq!(tokenizer.blank(), &[220u32, 50257]);
        Ok(())
    }

    #[test]
    fn decode_returns_the_text_of_a_token_run() -> Result<()> {
        let Some(dir) = checkpoint_dir() else {
            return Ok(());
        };
        let tokenizer = Tokenizer::load(&dir)?;
        let ids = [
            26410, 5562, 34592, 21596, 23786, 11389, 37960, 5708, 1546, 41908, 39823, 8090, 44561,
        ];
        // The reference's own facts file spells this run with a final `来`; the
        // last id, 44561, is the two bytes `出` + `来`.
        assert_eq!(tokenizer.decode(&ids), "你好这句话由手机上的模型说出来");
        // Bytes that are not valid UTF-8 decode to the replacement character, as
        // the reference's own decoder does; rank 222 is the lone byte 0x80.
        assert_eq!(tokenizer.decode(&[222]), "\u{FFFD}");
        assert_eq!(tokenizer.decode(&[0, 222, 220]), "!\u{FFFD} ");
        Ok(())
    }

    #[test]
    fn a_malformed_file_fails_with_its_line() {
        let line_1 = "IQ== 0\nIg== 1\n";
        // A rank that repeats, a gap, a rank out of range over 50256, and a line
        // that is not token-and-rank.
        assert!(parse_ranks("IQ== 0\nIQ== 0\n").is_err());
        assert!(parse_ranks("IQ== 0\nKA== 7\n").is_err());
        assert!(parse_ranks("IQ== 0\nIg== 99999\n").is_err());
        assert!(parse_ranks("IQ== 0\nhello\n").is_err());
        // A complete file is rejected only for its length: this one is too short.
        let error = parse_ranks(line_1).unwrap_err();
        assert!(matches!(error, Error::Other(message) if message.contains("line 3")));
    }
}
