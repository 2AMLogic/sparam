use sparam::touchstone::{read_file, write_string, WriteOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = read_file("tests/fixtures/touchstone_v1/load.s1p", None)?;

    let impedance = data.network.to_impedance()?;
    for (hertz, z) in impedance.frequencies().iter().zip(impedance.matrices()) {
        let z = z[(0, 0)];
        println!("{hertz} Hz: {:.3} {:+.3}j ohm", z.re, z.im);
    }

    let renormalized = data.network.renormalize(&[75.0])?;
    let text = write_string(&renormalized.into(), WriteOptions::default())?;
    print!("{text}");
    Ok(())
}
