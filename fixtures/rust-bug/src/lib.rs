// Library target so integration tests can import `rust_bug::add`.
pub fn add(a: i64, b: i64) -> i64 {
    a - b // BUG deterministik: seharusnya a + b
}
