//! GM107 `BIT I` executor and GPIO defaults against a real board VBIOS (Tesla M10).
//!
//! The ROM is not in the repository: point `NV_RS_GM107_ROM` at an image read from the PROM
//! window (BAR0 `0x300000`). Registers read 0 and nothing touches hardware.

use nv_rs_core::gpu::maxwell1_devinit::{self, Io};
use nv_rs_core::gpu::vbios_devinit::gm107_gpio::PrimaryGpio;

#[derive(Default)]
struct Lenient {
    writes: u32,
    gpio_calls: u32,
    gpio_pins: usize,
}

impl Io for Lenient {
    fn read32(&mut self, _reg: u32) -> Result<u32, i32> {
        Ok(0)
    }
    fn write32(&mut self, _reg: u32, _val: u32) -> Result<(), i32> {
        self.writes += 1;
        Ok(())
    }
    fn delay_us(&mut self, _us: u32) -> Result<(), i32> {
        Ok(())
    }
    fn configure_gpio(&mut self, rom: &[u8], excluded: &[u8]) -> Result<(), i32> {
        let primary = PrimaryGpio::parse(rom).map_err(|status| status.0 as i32)?;
        self.gpio_calls += 1;
        self.gpio_pins += primary.defaults(excluded).count();
        Ok(())
    }
}

#[test]
fn gm107_bit_i_script_and_gpio_defaults_run_to_completion() {
    let Ok(path) = std::env::var("NV_RS_GM107_ROM") else {
        eprintln!("skipped: set NV_RS_GM107_ROM to a GM107 VBIOS image");
        return;
    };
    let rom = std::fs::read(path).expect("ROM file");
    let mut io = Lenient::default();
    let result = maxwell1_devinit::exec_post(&rom, &mut io);
    println!(
        "{result:?}: {} writes, {} GPIO calls, {} pins",
        io.writes, io.gpio_calls, io.gpio_pins
    );
    assert!(result.is_ok(), "stopped early: {result:?}");
    assert!(io.writes > 500, "implausibly few writes: {}", io.writes);
    assert!(io.gpio_pins > 0, "no GPIO default applied");
}
