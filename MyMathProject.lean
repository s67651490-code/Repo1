import Mathlib

/- Starter verification file. -/

example : 2 + 2 = 4 := by norm_num

example (n : Nat) : n + 0 = n := by simp
