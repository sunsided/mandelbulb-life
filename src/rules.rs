//! 3D "Generations" rules on the 26-cell Moore neighbourhood, in the usual
//! `survive/birth/states` notation, e.g. `4/4/5`: an alive cell with 4 alive neighbours
//! survives, a dead cell with 4 is born, and cells take 5 states (dead, alive and three
//! dying steps).

/// A named rule.
pub struct Rule {
    /// Name shown in the panel.
    pub name: &'static str,
    /// `survive/birth/states`; counts are comma-separated numbers or `lo-hi` ranges.
    pub notation: &'static str,
}

/// The rules on offer; the first is the default.
pub const RULES: &[Rule] = &[
    Rule {
        name: "Spiky growth",
        notation: "0-3,7-9,11-13,18-21,23-24,26/4,13,17,20-26/4",
    },
    Rule {
        name: "Amoeba",
        notation: "9-26/5-7,12-13,15/5",
    },
    Rule {
        name: "Pyroclastic",
        notation: "4-7/6-8/10",
    },
    Rule {
        name: "Clouds",
        notation: "13-26/13-14,17-19/2",
    },
    Rule {
        name: "445",
        notation: "4/4/5",
    },
    Rule {
        name: "Builder",
        notation: "2,6,9/4,6,8-9/10",
    },
    Rule {
        name: "Slow decay",
        notation: "1,4,8,11,13-26/13-26/5",
    },
    Rule {
        name: "Bays 5766",
        notation: "5-7/6/2",
    },
];

impl Rule {
    /// Survive mask, birth mask and state count, as the shader takes them.
    ///
    /// # Panics
    ///
    /// On malformed notation; every entry of [`RULES`] is checked by a test.
    pub fn masks(&self) -> (u32, u32, u32) {
        let mut parts = self.notation.split('/');
        let mut next = || parts.next().expect("notation has three parts");
        let (survive, birth) = (mask(next()), mask(next()));
        let states = next().parse().expect("state count is a number");
        (survive, birth, states)
    }
}

/// Bit `n` set for every count `n` the list names.
fn mask(list: &str) -> u32 {
    list.split(',')
        .filter(|item| !item.is_empty())
        .map(|item| {
            let (lo, hi) = item.split_once('-').unwrap_or((item, item));
            let (lo, hi): (u32, u32) = (lo.parse().expect("count"), hi.parse().expect("count"));
            assert!(lo <= hi && hi <= 26, "counts run 0 to 26");
            (lo..=hi).fold(0, |m, n| m | 1 << n)
        })
        .fold(0, |m, item| m | item)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every rule parses, with at least two states.
    #[test]
    fn rules_parse() {
        for rule in RULES {
            assert!(rule.masks().2 >= 2, "{}", rule.name);
        }
    }

    /// Ranges and single counts set the right bits.
    #[test]
    fn masks_bits() {
        let rule = Rule {
            name: "t",
            notation: "4/0,2-3/5",
        };
        assert_eq!(rule.masks(), (1 << 4, 0b1101, 5));
    }
}
