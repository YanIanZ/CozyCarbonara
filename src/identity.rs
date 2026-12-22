//! Runtime identity for the pinned CozyQwen GGUF. Never modify the shards.
use crate::models::registry::COZY_QWEN;
use anyhow::{Result, ensure};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

// Offset of the string key length in verified shard 1, revision 3260a77d.
// Check the key and GGUF type before using the value. Fail closed on drift.
const TEMPLATE_OFFSET: u64 = 10_936_241;

fn branded_template(mut input: impl Read) -> Result<String> {
    let mut header = [0u8; 35];
    input.read_exact(&mut header)?;
    ensure!(
        &header == b"\x17\0\0\0\0\0\0\0tokenizer.chat_template\x08\0\0\0",
        "unexpected GGUF template header"
    );
    let mut bytes = [0u8; 8];
    input.read_exact(&mut bytes)?;
    let len = u64::from_le_bytes(bytes);
    ensure!((1..=24_000).contains(&len), "unexpected template size");
    let mut data = vec![0; len as usize];
    input.read_exact(&mut data)?;
    let template = String::from_utf8(data)?;
    let marker = r"<|im_start|>system\n";
    ensure!(
        template.matches(marker).count() == 1,
        "unexpected system template"
    );
    let identity = format!(
        r"{marker}Your name is CozyQwen. Your full model name is {COZY_QWEN}. When asked who you are or which model you are, give that exact full name in the language of the question. You are an assistant in CozyCarbonara based on Qwen4-35B-A3B.\n"
    );
    Ok(template.replacen(marker, &identity, 1))
}

pub fn configure(cmd: &mut std::process::Command, verified_path: &Path) -> Result<()> {
    let mut file = std::fs::File::open(verified_path)?;
    file.seek(SeekFrom::Start(TEMPLATE_OFFSET))?;
    cmd.args(["--load-mode", "mmap", "--lazy-mode", "on", "--no-repack"])
        .arg("--override-kv")
        .arg(format!("general.name=str:{COZY_QWEN}"))
        .arg("--chat-template")
        .arg(branded_template(file)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(text: &str) -> Vec<u8> {
        let mut data = b"\x17\0\0\0\0\0\0\0tokenizer.chat_template\x08\0\0\0".to_vec();
        data.extend((text.len() as u64).to_le_bytes());
        data.extend(text.as_bytes());
        data
    }
    #[test]
    fn preserves_reasoning_and_tools() {
        let data = fixture(r"{{ '<|im_start|>system\n' + effort }}{{ tools }}");
        let template = branded_template(data.as_slice()).unwrap();
        assert!(template.contains(COZY_QWEN));
        assert!(template.ends_with(r"\n' + effort }}{{ tools }}"));
    }
    #[test]
    fn rejects_invalid_templates() {
        for text in ["", "no system", r"<|im_start|>system\n<|im_start|>system\n"] {
            assert!(branded_template(fixture(text).as_slice()).is_err());
        }
        assert!(branded_template(&[0u8; 43][..]).is_err());
    }
}
