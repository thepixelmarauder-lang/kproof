#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// Immutable mathematical identity of an entry/context scalar parameter, loop-header variable, or bounded temp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymAtom {
    /// Indexes `contract.scalar_sym_table()` (both top-level Scalar params and ContextStruct Scalar64 fields).
    Param(usize),
    LoopVar(u32),
    Temp(u32),
}

/// Largest power of two (up to 64) that divides `v` (`0` is divisible by 64).
pub const fn pow2_align(v: u64) -> u64 {
    if v == 0 {
        64
    } else {
        let tz = v.trailing_zeros();
        if tz >= 6 {
            64
        } else {
            1u64 << tz
        }
    }
}

/// Exact mathematical value `atom + delta` (guaranteed free of u64 wraparound).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymExpr {
    pub atom: SymAtom,
    pub delta: i64,
}

/// Abstract scalar register value: unsigned range `[min, max]`, optional exact symbolic identity,
/// and guaranteed power-of-two divisibility (`align_mult` in `1..=64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymScalar {
    pub min: u64,
    pub max: u64,
    pub expr: Option<SymExpr>,
    pub align_mult: u64,
}

impl SymScalar {
    pub const fn top() -> Self {
        Self {
            min: 0,
            max: u64::MAX,
            expr: None,
            align_mult: 1,
        }
    }

    pub const fn top32() -> Self {
        Self {
            min: 0,
            max: u32::MAX as u64,
            expr: None,
            align_mult: 1,
        }
    }

    pub const fn constant(v: u64) -> Self {
        Self {
            min: v,
            max: v,
            expr: None,
            align_mult: pow2_align(v),
        }
    }

    pub const fn range(min: u64, max: u64) -> Self {
        Self {
            min,
            max,
            expr: None,
            align_mult: if min == max { pow2_align(min) } else { 1 },
        }
    }

    pub const fn is_const(&self) -> Option<u64> {
        if self.min == self.max {
            Some(self.min)
        } else {
            None
        }
    }
}


#[derive(Debug, Clone, Default)]
pub struct FactStore {
    bounds: BTreeMap<(SymAtom, SymAtom), i64>,
    atom_min: BTreeMap<SymAtom, u64>,
    atom_max: BTreeMap<SymAtom, u64>,
    /// Cumulative closure-step counter preventing repeated edge-tightening CPU amplification.
    /// Excluded from `PartialEq` so worklist state deduplication stays purely semantic.
    closure_steps: usize,
}

impl PartialEq for FactStore {
    fn eq(&self, other: &Self) -> bool {
        self.bounds == other.bounds
            && self.atom_min == other.atom_min
            && self.atom_max == other.atom_max
    }
}

impl Eq for FactStore {}

const MAX_FACT_ATOMS: usize = 512;
const MAX_CALL_CLOSURE_STEPS: usize = 2_048;
const MAX_TOTAL_CLOSURE_STEPS: usize = 16_384;

impl FactStore {
    pub fn closure_steps(&self) -> usize {
        self.closure_steps
    }

    pub fn bounds_len(&self) -> usize {
        self.bounds.len()
    }

    /// Tighten an atom's known bounds `[min, max]` and verify consistency against existing
    /// relational `bounds` edges transactionally. Returns `false` (without mutating) on contradiction.
    pub fn set_atom_bounds(&mut self, atom: SymAtom, min: u64, max: u64) -> bool {
        let cur_min = self.atom_min(atom);
        let cur_max = self.atom_max(atom);
        let new_min = cur_min.max(min);
        let new_max = cur_max.min(max);
        if new_min > new_max {
            return false;
        }
        if new_min == cur_min && new_max == cur_max {
            return true;
        }
        if matches!(atom, SymAtom::Temp(_))
            && !self.atom_min.contains_key(&atom)
            && !self.atom_max.contains_key(&atom)
            && (self.atom_min.len() >= MAX_FACT_ATOMS || self.atom_max.len() >= MAX_FACT_ATOMS)
        {
            // Hard DoS cap on transient Temp atom bounds (conservatively keeps [0, u64::MAX]).
            return true;
        }
        if self.bounds.is_empty() {
            self.atom_min.insert(atom, new_min);
            self.atom_max.insert(atom, new_max);
            return true;
        }
        // Always check direct incident edges on `atom` in O(E) before cloning/propagating.
        for (&(a, b), &c1) in &self.bounds {
            if a == atom {
                let b_max = self.atom_max(b) as i128;
                let implied_b_min = (new_min as i128) + (c1 as i128);
                if implied_b_min > b_max || implied_b_min > u64::MAX as i128 {
                    return false;
                }
            } else if b == atom {
                let a_min = self.atom_min(a) as i128;
                let implied_a_max = (new_max as i128) - (c1 as i128);
                if implied_a_max < a_min || implied_a_max < 0 {
                    return false;
                }
            }
        }
        if self.closure_steps >= MAX_TOTAL_CLOSURE_STEPS {
            // Budget exhausted: still record the direct tightened bound on `atom` (sound;
            // direct incident edges already checked above) without running O(32*E) fixpoint passes.
            self.atom_min.insert(atom, new_min);
            self.atom_max.insert(atom, new_max);
            return true;
        }
        let mut work = self.clone();
        work.atom_min.insert(atom, new_min);
        work.atom_max.insert(atom, new_max);
        if !work.propagate_bounds_only() {
            return false;
        }
        *self = work;
        true
    }

    fn propagate_bounds_only(&mut self) -> bool {
        let mut changed = true;
        let mut iters = 0;
        let mut call_steps = 0usize;
        'prop: while changed && iters < 32 {
            changed = false;
            iters += 1;
            for (&(a, b), &c1) in &self.bounds {
                call_steps += 1;
                self.closure_steps = self.closure_steps.saturating_add(1);
                if call_steps > MAX_CALL_CLOSURE_STEPS
                    || self.closure_steps > MAX_TOTAL_CLOSURE_STEPS
                {
                    break 'prop;
                }
                let a_min = self.atom_min(a) as i128;
                let b_max = self.atom_max(b) as i128;
                let implied_b_min = a_min + (c1 as i128);
                if implied_b_min > b_max || implied_b_min > u64::MAX as i128 {
                    return false;
                }
                if implied_b_min > self.atom_min(b) as i128
                    && (!matches!(b, SymAtom::Temp(_))
                        || self.atom_min.contains_key(&b)
                        || self.atom_min.len() < MAX_FACT_ATOMS)
                {
                    self.atom_min.insert(b, implied_b_min as u64);
                    changed = true;
                }
                let implied_a_max = b_max - (c1 as i128);
                if implied_a_max < a_min || implied_a_max < 0 {
                    return false;
                }
                if implied_a_max < self.atom_max(a) as i128
                    && (!matches!(a, SymAtom::Temp(_))
                        || self.atom_max.contains_key(&a)
                        || self.atom_max.len() < MAX_FACT_ATOMS)
                {
                    self.atom_max.insert(a, implied_a_max as u64);
                    changed = true;
                }
            }
        }
        true
    }

    pub fn atom_min(&self, atom: SymAtom) -> u64 {
        self.atom_min.get(&atom).copied().unwrap_or(0)
    }

    pub fn atom_max(&self, atom: SymAtom) -> u64 {
        self.atom_max.get(&atom).copied().unwrap_or(u64::MAX)
    }

    /// Record `lhs + offset <= rhs` and propagate transitive closure transactionally.
    /// Returns `false` (leaving `self` unmodified!) if this implies a contradiction.
    pub fn add_le(&mut self, lhs: SymAtom, offset: i64, rhs: SymAtom) -> bool {
        self.add_le_inner(lhs, offset, rhs, false)
    }

    /// Strict variant used when validating untrusted `LoopInvariant.facts`: returns `false`
    /// if the fact triggers a contradiction OR exceeds the FactStore capacity/closure budget.
    pub fn add_le_strict(&mut self, lhs: SymAtom, offset: i64, rhs: SymAtom) -> bool {
        self.add_le_inner(lhs, offset, rhs, true)
    }

    fn add_le_inner(
        &mut self,
        lhs: SymAtom,
        offset: i64,
        rhs: SymAtom,
        strict_budget: bool,
    ) -> bool {
        if lhs == rhs {
            return offset <= 0;
        }
        let existing = self.bounds.get(&(lhs, rhs)).copied();
        if let Some(old) = existing {
            if offset <= old {
                return true;
            }
        }
        // Always check direct reverse-edge & endpoint bounds BEFORE any capacity early-return!
        if let Some(&rev) = self.bounds.get(&(rhs, lhs)) {
            if (offset as i128) + (rev as i128) > 0 {
                return false;
            }
        }
        let direct_rhs_min = (self.atom_min(lhs) as i128) + (offset as i128);
        if direct_rhs_min > (self.atom_max(rhs) as i128) || direct_rhs_min > (u64::MAX as i128) {
            return false;
        }
        let direct_lhs_max = (self.atom_max(rhs) as i128) - (offset as i128);
        if direct_lhs_max < (self.atom_min(lhs) as i128) || direct_lhs_max < 0 {
            return false;
        }
        if existing.is_none() && self.bounds.len() >= 512 {
            // Hard cap on total stored relational bounds (strict mode rejects; live exploration drops conservatively).
            return !strict_budget;
        }
        if self.closure_steps >= MAX_TOTAL_CLOSURE_STEPS {
            // Budget exhausted: in strict mode fail closed; in live exploration drop the new edge
            // cleanly rather than committing an unclosed graph into `self`.
            return !strict_budget;
        }
        let mut work = self.clone();
        work.bounds.insert((lhs, rhs), offset);

        let mut changed = true;
        let mut iters = 0;
        let mut call_steps = 0usize;
        while changed && iters < 32 {
            changed = false;
            iters += 1;
            let snapshot: Vec<((SymAtom, SymAtom), i64)> =
                work.bounds.iter().map(|(&k, &v)| (k, v)).collect();
            let mut out_adj: BTreeMap<SymAtom, Vec<(SymAtom, i64)>> = BTreeMap::new();
            for &((a, b), c) in &snapshot {
                out_adj.entry(a).or_default().push((b, c));
            }

            // First pass (O(E)): verify every reverse-edge and tighten all endpoint bounds before closure budget can trip.
            for &((a, b), c1) in &snapshot {
                if let Some(&c2) = work.bounds.get(&(b, a)) {
                    if (c1 as i128) + (c2 as i128) > 0 {
                        return false;
                    }
                }
                let a_min = work.atom_min(a) as i128;
                let b_max = work.atom_max(b) as i128;
                let implied_b_min = a_min + (c1 as i128);
                if implied_b_min > b_max || implied_b_min > u64::MAX as i128 {
                    return false;
                }
                if implied_b_min > work.atom_min(b) as i128
                    && (!matches!(b, SymAtom::Temp(_))
                        || work.atom_min.contains_key(&b)
                        || work.atom_min.len() < MAX_FACT_ATOMS)
                {
                    work.atom_min.insert(b, implied_b_min as u64);
                    changed = true;
                }
                let implied_a_max = b_max - (c1 as i128);
                if implied_a_max < a_min || implied_a_max < 0 {
                    return false;
                }
                if implied_a_max < work.atom_max(a) as i128
                    && (!matches!(a, SymAtom::Temp(_))
                        || work.atom_max.contains_key(&a)
                        || work.atom_max.len() < MAX_FACT_ATOMS)
                {
                    work.atom_max.insert(a, implied_a_max as u64);
                    changed = true;
                }
            }

            // Second pass (indexed by source atom `b`, O(E * out_deg)): transitive closure & negative cycle check.
            for &((a, b), c1) in &snapshot {
                let Some(outgoing) = out_adj.get(&b) else {
                    continue;
                };
                for &(d, c2) in outgoing {
                    call_steps += 1;
                    work.closure_steps = work.closure_steps.saturating_add(1);
                    if call_steps > MAX_CALL_CLOSURE_STEPS
                        || work.closure_steps > MAX_TOTAL_CLOSURE_STEPS
                    {
                        // Discard partially closed `work` to keep `self` strictly transitively closed!
                        self.closure_steps = work.closure_steps;
                        return !strict_budget;
                    }
                    if a == d {
                        if (c1 as i128) + (c2 as i128) > 0 {
                            return false;
                        }
                    } else if let Some(sum) = c1.checked_add(c2) {
                        let cur = work.bounds.get(&(a, d)).copied();
                        if cur.map_or(work.bounds.len() < 512, |old| sum > old) {
                            work.bounds.insert((a, d), sum);
                            changed = true;
                        } else if strict_budget && cur.is_none() && work.bounds.len() >= 512 {
                            return false;
                        }
                    } else if strict_budget {
                        return false;
                    }
                }
            }
        }
        if changed {
            // Did not reach fixpoint within 32 iterations: fail closed in strict mode;
            // discard unclosed `work` in live exploration.
            self.closure_steps = work.closure_steps;
            return !strict_budget;
        }
        *self = work;
        true
    }

    pub fn proven_offset(&self, lhs: SymAtom, rhs: SymAtom) -> Option<i64> {
        if lhs == rhs {
            return Some(0);
        }
        self.bounds.get(&(lhs, rhs)).copied()
    }

    pub fn proves_expr_le(&self, a: SymAtom, da: i64, extra: i64, b: SymAtom, db: i64) -> bool {
        let needed = (da as i128) + (extra as i128) - (db as i128);
        if let Some(proven) = self.proven_offset(a, b) {
            if (proven as i128) >= needed {
                return true;
            }
        }
        let lhs_hi = (self.atom_max(a) as i128) + needed;
        let rhs_lo = self.atom_min(b) as i128;
        lhs_hi <= rhs_lo
    }

    pub fn proves_scalar_plus_le_param(&self, s: SymScalar, extra: u64, sym_id: usize) -> bool {
        let p_atom = SymAtom::Param(sym_id);
        let p_min = self.atom_min(p_atom);
        if let Some(hi) = s.max.checked_add(extra) {
            if hi <= p_min {
                return true;
            }
        }
        if let Some(expr) = s.expr {
            if let Ok(extra_i64) = i64::try_from(extra) {
                return self.proves_expr_le(expr.atom, expr.delta, extra_i64, p_atom, 0);
            }
        }
        false
    }

    pub fn proves_scalar_le_scalar(&self, lhs: SymScalar, extra: u64, rhs: SymScalar) -> bool {
        if let Some(hi) = lhs.max.checked_add(extra) {
            if hi <= rhs.min {
                return true;
            }
        }
        if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
            if let Ok(extra_i64) = i64::try_from(extra) {
                return self.proves_expr_le(le.atom, le.delta, extra_i64, re.atom, re.delta);
            }
        }
        false
    }
}

