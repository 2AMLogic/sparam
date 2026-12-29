#![allow(dead_code)]

pub mod deck;
pub mod oracle;
pub mod rational;

use sparam::network::{Complex, ComplexMatrix};

pub const TOLERANCE: f64 = 1e-12;

pub fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

pub fn real(value: f64) -> Complex<f64> {
    Complex::new(value, 0.0)
}

pub fn from_rows<const ROWS: usize, const COLUMNS: usize>(
    rows: &[[Complex<f64>; COLUMNS]; ROWS],
) -> ComplexMatrix {
    ComplexMatrix::from_fn(ROWS, COLUMNS, |row, column| rows[row][column])
}

pub fn from_pairs<const N: usize>(rows: &[[[f64; 2]; N]; N]) -> ComplexMatrix {
    ComplexMatrix::from_fn(N, N, |row, column| {
        let [re, im] = rows[row][column];
        Complex::new(re, im)
    })
}

pub fn max_abs_error(actual: &ComplexMatrix, expected: &ComplexMatrix) -> f64 {
    assert_eq!(actual.shape(), expected.shape(), "matrix shapes differ");
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (*a - *e).norm())
        .fold(0.0, f64::max)
}

pub fn assert_close(actual: &ComplexMatrix, expected: &ComplexMatrix, what: &str) {
    let error = max_abs_error(actual, expected);
    assert!(
        error <= TOLERANCE,
        "{what}: max abs error {error:e} exceeds {TOLERANCE:e}\nactual:\n{actual}\nexpected:\n{expected}"
    );
}
