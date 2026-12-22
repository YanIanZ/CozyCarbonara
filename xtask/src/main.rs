use anyhow::{Context, Result, ensure};
use std::{fs, process::Command};
type Version = [u32; 3];
fn parse(v: &str) -> Result<Version> {
    let parts = v
        .split('.')
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    parts
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected numeric major.minor.patch"))
}
fn version(text: &str) -> Result<Version> {
    let t: toml::Value = toml::from_str(text)?;
    parse(
        t["workspace"]["package"]["version"]
            .as_str()
            .context("version")?,
    )
}
fn show([a, b, c]: Version) -> String {
    format!("{a}.{b}.{c}")
}
fn validate(current: Version, base: Option<Version>, log: &str) -> Result<()> {
    ensure!(base.is_none_or(|v| current > v), "version collision");
    let prefix = format!("## [{}]", show(current));
    ensure!(
        log.lines().filter(|l| l.starts_with(&prefix)).count() == 1,
        "missing or duplicate changelog"
    );
    Ok(())
}
fn git(args: &[&str]) -> Result<String> {
    let output = Command::new("git").args(args).output()?;
    ensure!(output.status.success(), "git {args:?} failed");
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}
fn retry(previous: &str, head: &str, clean: bool) -> bool {
    previous == head && clean
}
fn next_patch(mut base: Version) -> Result<Version> {
    base[2] = base[2].checked_add(1).context("patch overflow")?;
    Ok(base)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let file = fs::read_to_string("Cargo.toml")?;
    let log = fs::read_to_string("CHANGELOG.md")?;
    let current = version(&file)?;
    if args == ["version"] {
        println!("cozy {}", show(current));
        return Ok(());
    }
    let prepare = args.first().is_some_and(|s| s == "prepare");
    ensure!(
        (prepare && args.len() >= 5) || args.first().is_some_and(|s| s == "check"),
        "prepare DATE MILESTONE SUMMARY BASE [PREVIOUS] | check [BASE PREVIOUS]"
    );
    let mut base = None;
    for r in &args[if prepare { 4 } else { 1 }..] {
        if r.is_empty() || r.chars().all(|c| c == '0') {
            continue;
        }
        if retry(
            &git(&["rev-parse", r])?,
            &git(&["rev-parse", "HEAD"])?,
            git(&["status", "--porcelain"])?.is_empty(),
        ) {
            continue;
        }
        base = base.max(Some(version(&git(&["show", &format!("{r}:Cargo.toml")])?)?));
    }
    if prepare {
        if base.is_none() && git(&["status", "--porcelain"])?.is_empty() {
            return validate(current, None, &log);
        }
        let next = next_patch(base.context("base required")?)?;
        if current < next {
            let new = show(next);
            let marker = format!("version = \"{}\"", show(current));
            ensure!(file.matches(&marker).count() == 1, "ambiguous version");
            let pos = log.find("## [").context("changelog heading")?;
            let updated = format!(
                "{}## [{new}] — {}\n\n### {}\n\n- {}\n\n{}",
                &log[..pos],
                args[1],
                args[2],
                args[3],
                &log[pos..]
            );
            validate(next, base, &updated)?;
            fs::write(
                "Cargo.toml",
                file.replace(&marker, &format!("version = \"{new}\"")),
            )?;
            fs::write("CHANGELOG.md", updated)?;
            ensure!(
                Command::new("cargo")
                    .args(["check", "--offline", "-p", "xtask"])
                    .output()?
                    .status
                    .success()
            );
            return Ok(());
        }
    }
    validate(current, base, &log)?;
    ensure!(env!("CARGO_PKG_VERSION") == show(current), "xtask mismatch");
    let out = Command::new("cargo")
        .args([
            "run",
            "--locked",
            "--quiet",
            "--bin",
            "cozy",
            "--",
            "--version",
        ])
        .output()?;
    ensure!(
        out.status.success()
            && String::from_utf8(out.stdout)?.trim() == format!("cozy {}", show(current)),
        "CLI mismatch"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retry_sha_only_if_clean() {
        assert!(retry("abc", "abc", true));
        assert!(!retry("abc", "abc", false));
        assert!(!retry("abc", "def", true));
    }
    #[test]
    fn second_revision_must_exceed_both_bases() {
        let base = [0, 1, 0];
        let previous = next_patch(base).unwrap();
        let v = next_patch(previous.max(base)).unwrap();
        assert_eq!(v, [0, 1, 2]);
        assert!(validate(v, Some(previous), "## [0.1.2]").is_ok());
    }
    #[test]
    fn dispatch() {
        let log = "## [0.1.0]\n## [0.1.1]";
        assert!(validate([0, 1, 0], None, log).is_ok());
        assert!(validate([0, 1, 1], Some([0, 1, 0]), log).is_ok());
        assert!(validate([0, 1, 1], Some([0, 1, 1]), log).is_err());
        assert!(validate([0, 1, 2], None, log).is_err());
        assert!(validate([0, 1, 1], None, &format!("{log}\n{log}")).is_err());
    }
}
