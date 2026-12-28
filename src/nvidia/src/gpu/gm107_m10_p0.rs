//! Tesla M10 (10de:13bd, 10de:1160): from the boot clocks to P0 without another driver.
//!
//! Port of nouveau's GK104/GM107 path (MIT, Ben Skeggs / Red Hat): the GDDR5 link-training data
//! (`gk104_ram_init`, `gk104_ram_train_init_0`), the PMU with its MEMX process (`gt215_pmu_*`,
//! `nvkm_memx_*`), and the core clocks (`gk104_clk_prog`). The two memory scripts are the ones
//! nouveau computes for this board, so only the two known entry states are accepted.
//!
//! MEMX pauses the framebuffer and locks the host out of the GPU. A BAR0 access during the pause
//! can end in a PCIe completion timeout. The caller must own the register window for the whole
//! call, and no engine may run yet.

#[path = "gm107_m10_p0_data.rs"]
mod data;

use super::maxwell1_devinit::{find_bit_entry, ramcfg_count, ramcfg_index, rd32, rd8};

pub trait Io {
    fn read32(&mut self, reg: u32) -> Result<u32, i32>;
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), i32>;
    /// Waits without giving up the register window.
    fn wait_us(&mut self, us: u32);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    Raised,
    /// The die already runs from the P0 memory clock.
    AlreadyRaised,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// Nothing was written.
    UnsupportedBoard,
    /// Nothing was written. The register does not hold a known entry value.
    EntryState {
        reg: u32,
        value: u32,
    },
    /// Nothing was written. A VBIOS table is missing or has an unknown format.
    Vbios,
    /// The memory clock is unchanged.
    Pmu(u32),
    /// The GPU does not answer after a memory script. It needs a bus reset, no further access.
    Lost,
    /// A step after the first memory script failed. The GPU needs a reset.
    Incomplete(u32),
    Io(i32),
}

impl From<i32> for Error {
    fn from(status: i32) -> Self {
        Self::Io(status)
    }
}

impl Error {
    /// The GPU still runs at its boot clocks and can be used.
    pub const fn is_harmless(self) -> bool {
        matches!(
            self,
            Self::UnsupportedBoard | Self::EntryState { .. } | Self::Vbios | Self::Pmu(_)
        )
    }
}

const BOARD: u32 = 0x1160_10de;
const BOOT0: u32 = 0x1173_d0a2;
const STRAP: u32 = 0x10_1000;
const MEM_SEL: u32 = 0x13_73f4;
const MEM_SEL_P0: u32 = 0x12;

const PMC_ENABLE: u32 = 0x200;
const PMC_ENABLE_PMU: u32 = 1 << 13;
const PMU_IRQ_ACK: u32 = 0x10_a004;
const PMU_IRQ_ENABLE: u32 = 0x10_a010;
const PMU_IRQ_DISABLE: u32 = 0x10_a014;
const PMU_IDLE: u32 = 0x10_a04c;
const PMU_CPUCTL: u32 = 0x10_a100;
const PMU_BOOTVEC: u32 = 0x10_a104;
const PMU_DMACTL: u32 = 0x10_a10c;
const PMU_IMEM: [u32; 3] = [0x10_a180, 0x10_a184, 0x10_a188];
const PMU_DMEM_PORT: u32 = 0x10_a1c0;
const PMU_DMEM_DATA: u32 = 0x10_a1c4;
const PMU_SEND_PUT: u32 = 0x10_a4a0;
const PMU_SEND_GET: u32 = 0x10_a4b0;
const PMU_RECV_PUT: u32 = 0x10_a4c8;
const PMU_RECV_GET: u32 = 0x10_a4cc;
const PMU_SEND_RING: u32 = 0x10_a4d0;
const PMU_RECV_RING: u32 = 0x10_a4dc;
const PMU_DMEM_OWNER: u32 = 0x10_a580;
const DMEM_WRITE: u32 = 1 << 24;
const DMEM_READ: u32 = 1 << 25;
const PROC_MEMX: u32 = 0x584d_454d;
const MEMX_INFO: u32 = 0;
const MEMX_EXEC: u32 = 1;
/// The scripts take at most 0.4 ms, and 2.2 ms if every wait in them times out.
const SCRIPT_QUIET_US: u32 = 10_000;
/// A script whose link training times out takes longer than this.
const SCRIPT_MAX_NS: u32 = 500_000;

/// Entry values that both states share.
///
/// The first three are the thermal events that the VBIOS arms: the enable mask, shutdown at 96 C
/// and slowdown at 91 C. The hardware handles them without a driver. With the slowdown threshold
/// below the die temperature, a kernel took twice as long on a die at 1114 MHz.
const ENTRY: [(u32, u32); 43] = [
    (0x02_0798, 0x0000_026a),
    (0x02_070c, 0x0000_1e60),
    (0x02_0718, 0x0000_025b),
    (0x13_73f0, 0x0000_0001),
    (0x13_73ec, 0x0001_0000),
    (0x13_2020, 0x2003_0001),
    (0x13_7320, 0x0000_0000),
    (0x13_7330, 0x8120_0634),
    (0x10_f200, 0x02cf_9800),
    (0x10_f300, 0x0000_000d),
    (0x10_f330, 0x0010_0030),
    (0x10_f338, 0x0030_0220),
    (0x10_f340, 0x0050_0000),
    (0x10_f344, 0x0060_0008),
    (0x10_f354, 0x0080_0000),
    (0x10_f808, 0x7aa0_0050),
    (0x10_f824, 0x0080_ffe7),
    (0x10_f830, 0x0027_1011),
    (0x10_f82c, 0x0015_0000),
    (0x10_f60c, 0xfd00_0050),
    (0x10_f248, 0x0d08_44d4),
    (0x10_f290, 0x040e_190a),
    (0x10_f294, 0x2031_0286),
    (0x10_f298, 0x8c04_0411),
    (0x10_f29c, 0x2200_114a),
    (0x10_f2a0, 0x4361_0033),
    (0x10_f2a4, 0xa6b2_70b2),
    (0x10_f2a8, 0x0200_860b),
    (0x10_f2cc, 0x0d07_3900),
    (0x10_f250, 0x0000_00a2),
    (0x10_f24c, 0x0d04_35ae),
    (0x13_7000, 0x0001_0000),
    (0x13_7040, 0x0001_0000),
    (0x13_70e0, 0x0001_0000),
    (0x13_7100, 0x0000_0000),
    (0x13_7140, 0x8710_0606),
    (0x02_0340, 0x0000_0060),
    (0x10_f694, 0x060a_060a),
    (0x10_f2e8, 0x0000_0006),
    (0x13_7120, 0x0000_0003),
    (0x13_7148, 0x8120_0202),
    (0x13_715c, 0x8120_0202),
    (0x13_7160, 0x0000_0003),
];
const ENTRY_POST: [(u32, u32); 6] = [
    (MEM_SEL, 0x0000_0001),
    (0x13_2000, 0x1801_0000),
    (0x13_2024, 0x0002_1d01),
    (0x13_2034, 0x0b34_1000),
    (0x10_f348, 0x0070_0188),
    (0x10_f978, 0x887a_3e09),
];
const ENTRY_STOCK: [(u32, u32); 6] = [
    (MEM_SEL, 0x0000_1111),
    (0x13_2000, 0x9801_0000),
    (0x13_2024, 0x0003_2c01),
    (0x13_2034, 0x08cd_1000),
    (0x10_f348, 0x0070_0088),
    (0x10_f978, 0x887a_3e0f),
];

/// `gk104_ram_prog_0`: register, mask, value for up to 1000 MHz, value for 2600 MHz.
const RAM_PROG: [(u32, u32, u32, u32); 7] = [
    (0x10_f468, 0x001f_f1ff, 0x0000_1005, 0x0005_0050),
    (0x10_f420, 0x0000_0001, 0x0000_0000, 0x0000_0001),
    (0x10_f430, 0x0000_0001, 0x0000_0001, 0x0000_0001),
    (0x10_f400, 0x0000_001f, 0x0000_0007, 0x0000_000f),
    (0x10_f410, 0x0000_0200, 0x0000_0200, 0x0000_0000),
    (0x10_f440, 0x00ff_ff00, 0x0044_4f00, 0x00f2_ff00),
    (0x10_f444, 0x0000_ffa0, 0x0000_0000, 0x0000_0020),
];

fn mask(io: &mut impl Io, reg: u32, clear: u32, set: u32) -> Result<(), i32> {
    let value = io.read32(reg)?;
    io.write32(reg, (value & !clear) | set)
}

/// Polls every 10 us. `false` when `value` did not show up in time.
fn poll(io: &mut impl Io, reg: u32, bits: u32, value: u32, us: u32) -> Result<bool, i32> {
    for _ in 0..us / 10 {
        if io.read32(reg)? & bits == value {
            return Ok(true);
        }
        io.wait_us(10);
    }
    Ok(false)
}

/// The VBIOS tables of `nvkm/subdev/bios/{M0205,M0209,rammap}.c`. Pointers must lie in `rom`.
struct Training<'a> {
    rom: &'a [u8],
    ramcfg: usize,
    /// Offset of the `M0209` entry data for each `M0205` type.
    types: [u8; 10],
    m0209: usize,
}

impl<'a> Training<'a> {
    fn parse(rom: &'a [u8], strap: u8) -> Option<Self> {
        let bit = find_bit_entry(rom, b'M')?;
        let m = usize::from(bit.offset);
        let ramcfg = usize::from(ramcfg_index(rom, strap).ok()?);
        let m0205 = rd32(rom, m + 5)? as usize;
        let m0209 = rd32(rom, m + 9)? as usize;
        if rd8(rom, m0205)? != 0x10 || rd8(rom, m0209)? != 0x10 {
            return None;
        }
        let at = |table: usize, field: usize| rd8(rom, table + field).map(usize::from);
        let (header, length, sub_length, sub_count, count) = (
            at(m0205, 1)?,
            at(m0205, 2)?,
            at(m0205, 3)?,
            at(m0205, 4)?,
            at(m0205, 5)?,
        );
        if ramcfg >= sub_count {
            return None;
        }
        let mut table = Self {
            rom,
            ramcfg,
            types: [u8::MAX; 10],
            m0209,
        };
        for index in 0..count {
            let entry = m0205 + header + index * (length + sub_count * sub_length);
            let kind = usize::from(rd8(rom, entry)? & 0x0f);
            if let Some(slot) = table.types.get_mut(kind) {
                *slot = rd8(rom, entry + length + ramcfg * sub_length)?;
            }
        }
        // Reject a table that is not complete before anything is written.
        for kind in [0, 1, 4, 6, 7, 8, 9] {
            for index in 0..0x100 {
                table.value(kind, index)?;
            }
        }
        Some(table)
    }

    fn raw(&self, entry: usize, index: usize) -> Option<(u8, usize, u32)> {
        let at = |field: usize| rd8(self.rom, self.m0209 + field).map(usize::from);
        if entry >= at(4)? {
            return None;
        }
        let entry = self.m0209 + at(1)? + entry * (at(2)? + at(3)?);
        let bits = usize::from(rd8(self.rom, entry)? & 0x3f);
        let modulo = usize::from(rd8(self.rom, entry + 1)?);
        if bits == 0 || bits > 32 || modulo == 0 {
            return None;
        }
        let bit = (index % modulo) * bits;
        let value = rd32(self.rom, entry + at(2)? + bit / 8)? >> (bit % 8);
        Some((
            rd8(self.rom, entry + 2)? & 7,
            usize::from(rd8(self.rom, entry + 3)?),
            value & (u32::MAX >> (32 - bits)),
        ))
    }

    fn value(&self, kind: usize, index: usize) -> Option<u32> {
        match self.raw(usize::from(self.types[kind]), index)? {
            (1, _, value) => Some(value),
            // The value is an index into another entry of the same table.
            (2, remap, value) => self.raw(remap, value as usize).map(|(_, _, value)| value),
            _ => None,
        }
    }

    /// `gk104_ram_init`: the RAM map scripts for the modes that are not active, then the patterns.
    fn write(&self, io: &mut impl Io) -> Result<(), Error> {
        let rammap = find_bit_entry(self.rom, b'P')
            .and_then(|bit| rd32(self.rom, usize::from(bit.offset) + 4))
            .ok_or(Error::Vbios)? as usize;
        let scripts = rd32(self.rom, rammap + 0x10).ok_or(Error::Vbios)? as usize;
        let count = rd8(self.rom, rammap + 0x14).ok_or(Error::Vbios)?;
        // Dry run first, so that an unknown opcode is found before the first write.
        for index in 0..count {
            self.script(scripts, index, None::<&mut NoIo>)?;
        }
        let active = io.read32(0x10_f65c)? & 0xf0;
        for index in 0..count {
            if u32::from(index) != active >> 4 {
                mask(io, 0x10_f65c, 0xf0, u32::from(index) << 4)?;
                self.script(scripts, index, Some(&mut *io))?;
            }
        }
        mask(io, 0x10_f65c, 0xf0, active)?;
        mask(io, 0x10_f584, 0x1100_0000, 0)?;
        io.write32(0x10_ecc0, u32::MAX)?;
        mask(io, 0x10_f160, 0x10, 0x10)?;

        let value = |kind, index| self.value(kind, index).ok_or(Error::Vbios);
        for index in 0..0x30usize {
            for side in [0, 4] {
                io.write32(0x10_f968 + side, (index as u32) << 8)?;
                io.write32(0x10_f920 + side, value(8, index)? << 4 | value(6, index)?)?;
                io.write32(0x10_f918 + side, value(0, index)?)?;
                io.write32(
                    0x10_f920 + side,
                    0x100 | value(9, index)? << 4 | value(7, index)?,
                )?;
                io.write32(0x10_f918 + side, value(1, index)?)?;
            }
        }
        for side in [0, 4] {
            for index in 0..0x100usize {
                io.write32(0x10_f968 + side, index as u32)?;
                io.write32(0x10_f900 + side, value(4, index)?)?;
            }
        }
        Ok(())
    }

    /// The scripts of this board only use `INIT_RAM_RESTRICT_ZM_REG_GROUP` (0x8f).
    fn script(&self, table: usize, index: u8, io: Option<&mut impl Io>) -> Result<(), Error> {
        let byte = |at: usize| rd8(self.rom, at).ok_or(Error::Vbios);
        let word = |at: usize| rd32(self.rom, at).ok_or(Error::Vbios);
        let groups = usize::from(ramcfg_count(self.rom));
        let mut at = word(table + usize::from(index) * 4)? as usize;
        let mut io = io;
        if self.ramcfg >= groups {
            return Err(Error::Vbios);
        }
        // Bounded: every pass moves on by at least 7 bytes in a 64 KiB image.
        loop {
            match byte(at)? {
                0x71 => return Ok(()),
                0x8f => {
                    let (reg, step, count) =
                        (word(at + 1)?, u32::from(byte(at + 5)?), byte(at + 6)?);
                    at += 7;
                    for item in 0..u32::from(count) {
                        let value = word(at + 4 * self.ramcfg)?;
                        if let Some(io) = io.as_deref_mut() {
                            io.write32(reg + item * step, value)?;
                        }
                        at += 4 * groups;
                    }
                }
                _ => return Err(Error::Vbios),
            }
        }
    }
}

/// Only the type for a dry run of [`Training::script`].
struct NoIo;
impl Io for NoIo {
    fn read32(&mut self, _: u32) -> Result<u32, i32> {
        Err(-5)
    }
    fn write32(&mut self, _: u32, _: u32) -> Result<(), i32> {
        Err(-5)
    }
    fn wait_us(&mut self, _: u32) {}
}

/// `gt215_pmu_*`, polled instead of interrupt driven.
struct Pmu {
    send: u32,
    recv: u32,
}

impl Pmu {
    fn load(io: &mut impl Io) -> Result<Self, Error> {
        if io.read32(PMC_ENABLE)? & PMC_ENABLE_PMU != 0 {
            io.write32(PMU_IRQ_DISABLE, 0xffff)?;
            if !poll(io, PMU_IDLE, u32::MAX, 0, 2_000_000)? {
                return Err(Error::Pmu(1));
            }
        }
        mask(io, PMC_ENABLE, PMC_ENABLE_PMU, 0)?;
        io.read32(PMC_ENABLE)?;
        mask(io, PMC_ENABLE, 0, PMC_ENABLE_PMU)?;
        io.read32(PMC_ENABLE)?;
        if !poll(io, PMU_DMACTL, 6, 0, 2_000_000)? {
            return Err(Error::Pmu(2));
        }
        io.write32(PMU_DMEM_PORT, DMEM_WRITE)?;
        for word in &data::PMU_DATA {
            io.write32(PMU_DMEM_DATA, *word)?;
        }
        io.write32(PMU_IMEM[0], DMEM_WRITE)?;
        for (index, word) in data::PMU_CODE.iter().enumerate() {
            if index % 64 == 0 {
                io.write32(PMU_IMEM[2], index as u32 / 64)?;
            }
            io.write32(PMU_IMEM[1], *word)?;
        }
        io.write32(PMU_DMEM_PORT, DMEM_READ)?;
        for word in &data::PMU_DATA {
            if io.read32(PMU_DMEM_DATA)? != *word {
                return Err(Error::Pmu(3));
            }
        }
        io.write32(PMU_DMACTL, 0)?;
        io.write32(PMU_BOOTVEC, 0)?;
        io.write32(PMU_CPUCTL, 2)?;
        for _ in 0..2_000 {
            let (send, recv) = (io.read32(PMU_SEND_RING)?, io.read32(PMU_RECV_RING)?);
            if send != 0 && recv != 0 {
                io.write32(PMU_IRQ_ENABLE, 0xe0)?;
                return Ok(Self {
                    send: send & 0xffff,
                    recv: recv & 0xffff,
                });
            }
            io.wait_us(1_000);
        }
        Err(Error::Pmu(4))
    }

    fn own_dmem(io: &mut impl Io, owner: u32) -> Result<(), Error> {
        for _ in 0..20_000 {
            io.write32(PMU_DMEM_OWNER, owner)?;
            if io.read32(PMU_DMEM_OWNER)? == owner {
                return Ok(());
            }
        }
        Err(Error::Pmu(5))
    }

    fn call(
        &self,
        io: &mut impl Io,
        message: u32,
        args: [u32; 2],
        quiet_us: u32,
    ) -> Result<[u32; 2], Error> {
        let put = io.read32(PMU_SEND_PUT)?;
        if !poll(io, PMU_SEND_GET, u32::MAX, put, 100_000)? {
            return Err(Error::Pmu(6));
        }
        Self::own_dmem(io, 1)?;
        io.write32(PMU_DMEM_PORT, DMEM_WRITE | (((put & 7) << 4) + self.send))?;
        for word in [PROC_MEMX, message, args[0], args[1]] {
            io.write32(PMU_DMEM_DATA, word)?;
        }
        io.write32(PMU_DMEM_OWNER, 0)?;
        io.read32(PMU_DMEM_OWNER)?;
        // The doorbell is the last access: the script locks the host out when the PMU sees it.
        io.write32(PMU_SEND_PUT, (put + 1) & 15)?;
        io.wait_us(quiet_us);
        if io.read32(0)? == u32::MAX {
            return Err(Error::Lost);
        }
        let get = io.read32(PMU_RECV_GET)?;
        let mut waited = 0;
        while io.read32(PMU_RECV_PUT)? == get {
            if waited == 1_000 {
                return Err(Error::Pmu(7));
            }
            waited += 1;
            io.wait_us(100);
        }
        io.write32(PMU_IRQ_ACK, 0x40)?;
        Self::own_dmem(io, 2)?;
        io.write32(PMU_DMEM_PORT, DMEM_READ | (((get & 7) << 4) + self.recv))?;
        let mut reply = [0u32; 4];
        for word in &mut reply {
            *word = io.read32(PMU_DMEM_DATA)?;
        }
        io.write32(PMU_RECV_GET, (get + 1) & 15)?;
        io.write32(PMU_DMEM_OWNER, 0)?;
        if reply[0] != PROC_MEMX || reply[1] != message {
            return Err(Error::Pmu(8));
        }
        Ok([reply[2], reply[3]])
    }

    /// Runs one packed MEMX script and returns the framebuffer pause in ns.
    fn run(&self, io: &mut impl Io, script: &[u32]) -> Result<u32, Error> {
        let [base, size] = self.call(io, MEMX_INFO, [0, 0], 1_000)?;
        if script.len() * 4 > size as usize {
            return Err(Error::Pmu(9));
        }
        Self::own_dmem(io, 3)?;
        io.write32(PMU_DMEM_PORT, DMEM_WRITE | base)?;
        for word in script {
            io.write32(PMU_DMEM_DATA, *word)?;
        }
        let end = io.read32(PMU_DMEM_PORT)? & 0x00ff_ffff;
        io.write32(PMU_DMEM_OWNER, 0)?;
        if end != base + 4 * script.len() as u32 {
            return Err(Error::Pmu(10));
        }
        let [pause, _] = self.call(io, MEMX_EXEC, [base, end], SCRIPT_QUIET_US)?;
        Ok(pause)
    }
}

fn ram_prog(io: &mut impl Io, high: bool) -> Result<(), i32> {
    for &(reg, bits, low_value, high_value) in &RAM_PROG {
        mask(io, reg, bits, if high { high_value } else { low_value })?;
    }
    Ok(())
}

/// `gk104_clk_prog` with nouveau's values for 1037 MHz, after the voltage for them.
fn core_clocks(io: &mut impl Io, core: Core) -> Result<(), Error> {
    let (duty, graphics, hub07, hub06) = core.point();
    io.write32(0x02_0340, 0x60)?;
    io.write32(0x02_0344, 1 << 31 | duty)?;
    if !poll(io, 0x02_0344, 1 << 31, 0, 50_000)? {
        return Err(Error::Incomplete(0x02_0344));
    }
    io.wait_us(2_000);
    mask(io, 0x13_71d4, 0x8000_003f, 0)?;
    io.write32(0x13_7164, 3)?;
    for index in 0..3 {
        mask(io, 0x13_7100, 1 << index, 0)?;
        if !poll(io, 0x13_7100, 1 << index, 0, 2_000_000)? {
            return Err(Error::Incomplete(0x13_7100));
        }
    }
    for index in [7, 8, 12, 14] {
        mask(io, 0x13_7160 + 4 * index, 0x100, 0)?;
    }
    // No adaptive part: coefficient 0, taken over with the strobe in 0x137014 bit 7.
    mask(io, 0x13_7014, 0x80, 0x80)?;
    mask(io, 0x13_7010, 0x7f, 0)?;
    mask(io, 0x13_7014, 0x80, 0)?;
    for &(pll, coefficients) in &[
        (0x13_7000, graphics),
        (0x13_7020, 0),
        (0x13_7040, hub07),
        (0x13_70e0, hub06),
    ] {
        mask(io, pll, 4, 0)?;
        mask(io, pll, 1, 0)?;
        if coefficients != 0 {
            io.write32(pll + 4, coefficients)?;
            mask(io, pll, 1, 1)?;
            mask(io, pll, 0x10, 0)?;
            if !poll(io, pll, 1 << 17, 1 << 17, 2_000_000)? {
                return Err(Error::Incomplete(pll));
            }
            // The clock readout wants bit 17, so lock detection of the graphics PLL stays on.
            if pll != 0x13_7000 {
                mask(io, pll, 0x10, 0x10)?;
            }
            mask(io, pll, 4, 4)?;
        }
    }
    mask(io, 0x13_726c, 0x3f00, 0)?;
    mask(io, 0x13_7270, 0x3f, 0x8000_0001)?;
    mask(io, 0x13_7288, 0x3f, 0x8000_0004)?;
    for bit in [1, 4] {
        mask(io, 0x13_7100, bit, bit)?;
        if !poll(io, 0x13_7100, bit, bit, 2_000_000)? {
            return Err(Error::Incomplete(0x13_7100));
        }
    }
    mask(io, 0x13_717c, 0x4000_0000, 0x4000_0000)?;
    mask(io, 0x13_717c, 0x100, 0x100)?;
    Ok(())
}

/// Fixed core clock and voltage. The adaptive range of the PLL (0x137010) stays at zero after POST,
/// so the core runs at exactly this clock on every die.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Core {
    /// 1037 MHz at the VBIOS voltage for it.
    Base,
    /// 1114 MHz. Stock 580 held 1124 to 1176 MHz on eight dies under load, with a voltage duty of
    /// 0x53 to 0x57. This is below the lowest of those clocks, at the highest of those voltages.
    Load,
}

impl Core {
    pub const fn from_level(level: u32) -> Option<Self> {
        match level {
            1 => Some(Self::Base),
            2 => Some(Self::Load),
            _ => None,
        }
    }

    /// Voltage duty (period 0x60) and the coefficients of the graphics PLL (202.5 MHz * N / M), the
    /// HUBK07 and the HUBK06 PLL (405 MHz * N / M). The hub clocks are 92 % and 90 % of the core clock.
    const fn point(self) -> (u32, u32, u32, u32) {
        match self {
            Self::Base => (0x48, 0x0001_2908, 0x0001_441d, 0x0001_2711),
            Self::Load => (0x57, 0x0001_2c08, 0x0001_260f, 0x0001_3415),
        }
    }
}

/// Raises memory to 2600 MHz (5200 MT/s) and the core to the clock of `core`.
///
/// A die that is already in P0 keeps its core clock, whatever `core` asks for.
/// There is no way back to P8. The only thermal limits are the hardware ones in [`ENTRY`].
/// `subsystem` holds the subsystem device in bits 31:16 and the vendor in bits 15:0. `rom` is the
/// first 64 KiB of the VBIOS.
pub fn raise(
    io: &mut impl Io,
    device: u16,
    subsystem: u32,
    rom: &[u8],
    core: Core,
) -> Result<Outcome, Error> {
    if device != 0x13bd || subsystem != BOARD || io.read32(0)? != BOOT0 {
        return Err(Error::UnsupportedBoard);
    }
    let (entry, scripts): (_, [&[u32]; 2]) = match io.read32(MEM_SEL)? {
        MEM_SEL_P0 => return Ok(Outcome::AlreadyRaised),
        0x1 => (&ENTRY_POST, [&data::AFTER_POST_1, &data::AFTER_POST_2]),
        _ => (&ENTRY_STOCK, [&data::AFTER_STOCK_1, &data::AFTER_STOCK_2]),
    };
    for &(reg, expected) in ENTRY.iter().chain(entry) {
        let value = io.read32(reg)?;
        if value != expected {
            return Err(Error::EntryState { reg, value });
        }
    }
    let strap = (io.read32(STRAP)? >> 2) as u8 & 0x0f;
    let training = Training::parse(rom, strap).ok_or(Error::Vbios)?;
    training.write(io)?;
    let pmu = Pmu::load(io)?;
    for (step, script) in scripts.into_iter().enumerate() {
        ram_prog(io, false)?;
        // Only an error before the first script leaves the boot clocks in place.
        let pause = match pmu.run(io, script) {
            Err(Error::Pmu(code)) if step > 0 || code == 7 || code == 8 => {
                return Err(Error::Incomplete(code));
            }
            other => other?,
        };
        if pause > SCRIPT_MAX_NS {
            return Err(Error::Incomplete(pause));
        }
        ram_prog(io, step == 1)?;
    }
    if io.read32(MEM_SEL)? != MEM_SEL_P0 {
        return Err(Error::Incomplete(MEM_SEL));
    }
    core_clocks(io, core)?;
    io.write32(PMU_IRQ_DISABLE, 0x60)?;
    Ok(Outcome::Raised)
}

#[cfg(test)]
#[path = "gm107_m10_p0_tests.rs"]
mod tests;
