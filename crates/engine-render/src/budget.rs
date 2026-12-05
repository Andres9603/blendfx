//! Presupuesto de un conjunto de buffers que comparten vida útil.
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub struct VramBudgeter {
    remaining: u64,
}

impl VramBudgeter {
    /// wgpu 24 no expone VRAM libre portátil. El llamador aporta un presupuesto explícito.
    pub fn new(available_bytes: u64) -> Self {
        Self {
            remaining: available_bytes - available_bytes.div_ceil(4),
        }
    }

    pub fn reserve(&mut self, count: u64, stride: u64, buffer_limit: u64) -> Result<u64> {
        let bytes = count
            .checked_mul(stride)
            .ok_or_else(|| anyhow::anyhow!("Desbordamiento de tamaño del buffer"))?;
        ensure!(
            bytes > 0 && bytes <= buffer_limit,
            "Tamaño de buffer incompatible: {bytes}"
        );
        self.remaining = self.remaining.checked_sub(bytes).ok_or_else(|| {
            anyhow::anyhow!("El conjunto de buffers excede el 75 % del presupuesto")
        })?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reservations_are_cumulative_and_fail_atomically() {
        let mut budget = VramBudgeter::new(101);
        assert_eq!(budget.reserve(16, 4, 64).unwrap(), 64);
        assert!(budget.reserve(u64::MAX, 2, u64::MAX).is_err());
        assert!(budget.reserve(12, 1, 64).is_err());
        assert!(budget.reserve(11, 1, 10).is_err());
        assert_eq!(budget.reserve(11, 1, 11).unwrap(), 11);
    }
}
