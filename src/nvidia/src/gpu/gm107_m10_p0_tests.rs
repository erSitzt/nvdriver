extern crate std;

use super::*;
use std::{collections::BTreeMap, vec, vec::Vec};

/// Registers, PMU DMEM port and message rings of a die in one of the two entry states.
struct Die {
    regs: BTreeMap<u32, u32>,
    dmem: BTreeMap<u32, u32>,
    port: u32,
    writes: Vec<(u32, u32)>,
    pause_ns: u32,
    /// Number of the MEMX execution that never ends.
    hang_at: Option<u32>,
    executed: u32,
    lost: bool,
    touched_after_loss: u32,
}

impl Die {
    fn new(entry: &[(u32, u32)]) -> Self {
        let mut regs: BTreeMap<u32, u32> = ENTRY.iter().chain(entry).copied().collect();
        regs.extend([
            (0, BOOT0),
            (STRAP, 0x8040_009e),
            (PMC_ENABLE, 0xf031_316c),
            (PMU_SEND_RING, 0x0080_0270),
            (PMU_RECV_RING, 0x0080_02f0),
            (0x13_717c, 0x6000_0003),
            (0x13_7270, 0x8120_0303),
            (0x13_7288, 0x0110_0606),
        ]);
        Self {
            regs,
            dmem: BTreeMap::new(),
            port: 0,
            writes: vec![],
            pause_ns: 380_000,
            hang_at: None,
            executed: 0,
            lost: false,
            touched_after_loss: 0,
        }
    }

    fn doorbell(&mut self, put: u32) {
        let slot = 0x270 + ((put.wrapping_sub(1) & 7) << 4);
        let message = self.dmem[&(slot + 4)];
        let reply = if message == MEMX_INFO {
            [PROC_MEMX, message, 0x3cc, 0x800]
        } else {
            self.executed += 1;
            if self.hang_at == Some(self.executed) {
                self.lost = true;
                return;
            }
            if self.executed == 2 {
                self.regs.insert(MEM_SEL, MEM_SEL_P0);
            }
            [PROC_MEMX, message, self.pause_ns, 0]
        };
        let received = self.regs.get(&PMU_RECV_PUT).copied().unwrap_or(0);
        for (index, word) in reply.into_iter().enumerate() {
            let at = 0x2f0 + ((received & 7) << 4) + 4 * index as u32;
            self.dmem.insert(at, word);
        }
        self.regs.insert(PMU_RECV_PUT, (received + 1) & 15);
        self.regs.insert(PMU_SEND_GET, put);
    }
}

impl Io for Die {
    fn read32(&mut self, reg: u32) -> Result<u32, i32> {
        if self.lost {
            self.touched_after_loss += 1;
            return Ok(u32::MAX);
        }
        let value = self.regs.get(&reg).copied().unwrap_or(0);
        Ok(match reg {
            PMU_DMEM_DATA => {
                self.port += 4;
                self.dmem.get(&(self.port - 4)).copied().unwrap_or(0)
            }
            PMU_DMEM_PORT => DMEM_WRITE | self.port,
            0x13_7000 | 0x13_7040 | 0x13_70e0 if value & 1 != 0 => value | 1 << 17,
            _ => value,
        })
    }
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), i32> {
        self.touched_after_loss += u32::from(self.lost);
        self.writes.push((reg, value));
        match reg {
            PMU_DMEM_PORT => self.port = value & 0xffff,
            PMU_DMEM_DATA => {
                self.dmem.insert(self.port, value);
                self.port += 4;
            }
            0x02_0344 => {
                self.regs.insert(reg, value & !(1 << 31));
            }
            PMU_SEND_PUT => {
                self.regs.insert(reg, value);
                self.doorbell(value);
            }
            _ => {
                self.regs.insert(reg, value);
            }
        }
        Ok(())
    }
    fn wait_us(&mut self, _: u32) {}
}

const DEVICE: u16 = 0x13bd;

/// (opcode, payload words) of a packed script.
fn decode(script: &[u32]) -> Vec<(u32, &[u32])> {
    let mut rest = script;
    let mut ops = vec![];
    while let Some((head, tail)) = rest.split_first() {
        let (payload, next) = tail.split_at((head >> 16) as usize);
        ops.push((head & 0xffff, payload));
        rest = next;
    }
    ops
}

#[test]
fn scripts_pause_once_and_leave_the_refresh_on() {
    for (script, refresh) in [
        (&data::AFTER_POST_1[..], 0x02cf_9800),
        (&data::AFTER_POST_2[..], 0x02cf_1800),
        (&data::AFTER_STOCK_1[..], 0x02cf_9800),
        (&data::AFTER_STOCK_2[..], 0x02cf_1800),
    ] {
        let ops = decode(script);
        assert_eq!(ops[0], (1, &[][..]), "ENTER first");
        assert_eq!(ops.iter().filter(|op| op.0 == 1).count(), 1);
        assert_eq!(
            ops[ops.len() - 2],
            (2, &[][..]),
            "LEAVE before the last write"
        );
        assert_eq!(ops[ops.len() - 1], (3, &[0x10_f200, refresh][..]));
        for (opcode, payload) in ops {
            match opcode {
                1 | 2 => assert!(payload.is_empty()),
                3 => assert_eq!(payload.len() % 2, 0),
                // The PMU handles one WAIT or DELAY per header only. Times are in ns.
                4 => assert!(payload.len() == 4 && payload[3] <= 500_000),
                5 => assert!(payload.len() == 1 && payload[0] <= 20_000),
                other => panic!("opcode {other}"),
            }
        }
        assert!(script.len() * 4 <= 0x800);
    }
}

#[test]
fn other_boards_and_unknown_states_are_left_alone() {
    let mut die = Die::new(&ENTRY_POST);
    for (device, subsystem) in [(0x1380, BOARD), (DEVICE, 0x1161_10de)] {
        assert_eq!(
            raise(&mut die, device, subsystem, &[], Core::Base),
            Err(Error::UnsupportedBoard)
        );
    }
    for &(reg, value) in ENTRY.iter().chain(&ENTRY_POST[1..]) {
        let mut die = Die::new(&ENTRY_POST);
        die.regs.insert(reg, value ^ 4);
        let result = raise(&mut die, DEVICE, BOARD, &[], Core::Base);
        assert_eq!(
            result,
            Err(Error::EntryState {
                reg,
                value: value ^ 4
            })
        );
        assert!(die.writes.is_empty());
    }
    assert_eq!(
        raise(&mut die, DEVICE, BOARD, &[], Core::Base),
        Err(Error::Vbios)
    );
    assert!(die.writes.is_empty());
    die.regs.insert(MEM_SEL, MEM_SEL_P0);
    assert_eq!(
        raise(&mut die, DEVICE, BOARD, &[], Core::Base),
        Ok(Outcome::AlreadyRaised)
    );
    assert!(die.writes.is_empty());
}

fn rom() -> Option<Vec<u8>> {
    let path = std::env::var_os("NV_RS_GM107_ROM")?;
    let mut rom = std::fs::read(path).expect("read NV_RS_GM107_ROM");
    rom.truncate(0x1_0000);
    Some(rom)
}

#[test]
fn both_entry_states_reach_p0() {
    let Some(rom) = rom() else { return };
    for (entry, name, core, duty, graphics, hub07, hub06) in [
        (
            &ENTRY_POST,
            "post",
            Core::Base,
            0x48,
            0x0001_2908,
            0x0001_441d,
            0x0001_2711,
        ),
        (
            &ENTRY_STOCK,
            "stock",
            Core::Base,
            0x48,
            0x0001_2908,
            0x0001_441d,
            0x0001_2711,
        ),
        (
            &ENTRY_POST,
            "post2",
            Core::Load,
            0x57,
            0x0001_2c08,
            0x0001_260f,
            0x0001_3415,
        ),
        (
            &ENTRY_STOCK,
            "stock2",
            Core::Load,
            0x57,
            0x0001_2c08,
            0x0001_260f,
            0x0001_3415,
        ),
    ] {
        let mut die = Die::new(entry);
        assert_eq!(
            raise(&mut die, DEVICE, BOARD, &rom, core),
            Ok(Outcome::Raised)
        );
        for (reg, value) in [
            (0x02_0344, duty),
            (0x13_7004, graphics),
            (0x13_7044, hub07),
            (0x13_70e4, hub06),
            (0x13_7100, 5),
            (0x13_717c, 0x6000_0103),
            (0x13_7270, 0x8120_0301),
            (0x13_7288, 0x8110_0604),
        ] {
            assert_eq!(die.regs[&reg], value, "{reg:06x}");
        }
        if let Some(out) = std::env::var_os("NV_RS_M10_WRITES") {
            let list: Vec<_> = die
                .writes
                .iter()
                .map(|w| std::format!("{:06x} {:08x}", w.0, w.1))
                .collect();
            std::fs::write(
                std::format!("{}.{name}", out.to_string_lossy()),
                list.join("\n"),
            )
            .unwrap();
        }
    }
}

#[test]
fn a_pause_that_never_ends_stops_all_access() {
    let Some(rom) = rom() else { return };
    for step in [1, 2] {
        let mut die = Die::new(&ENTRY_POST);
        die.hang_at = Some(step);
        assert_eq!(
            raise(&mut die, DEVICE, BOARD, &rom, Core::Base),
            Err(Error::Lost)
        );
        assert_eq!(die.touched_after_loss, 1, "only the check itself");
    }
}

#[test]
fn a_timed_out_link_training_is_an_error() {
    let Some(rom) = rom() else { return };
    let mut die = Die::new(&ENTRY_POST);
    die.pause_ns = 1_062_784;
    assert_eq!(
        raise(&mut die, DEVICE, BOARD, &rom, Core::Base),
        Err(Error::Incomplete(1_062_784))
    );
    assert!(
        die.writes.iter().all(|write| write.0 != 0x02_0344),
        "voltage untouched"
    );
}

#[test]
fn only_the_two_levels_ask_for_a_switch() {
    assert_eq!(Core::from_level(0), None);
    assert_eq!(Core::from_level(1), Some(Core::Base));
    assert_eq!(Core::from_level(2), Some(Core::Load));
    assert_eq!(Core::from_level(3), None);
}
