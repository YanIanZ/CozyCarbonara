use rust_bug::add;

#[test]
fn add_should_sum() {
    assert_eq!(add(2, 3), 5);
}

#[test]
fn add_zero() {
    assert_eq!(add(0, 7), 7);
}
