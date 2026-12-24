"""Additional source-grounded, Std-only actions for the four formal training families."""

EXTRA = {
    "abel": [
        dict(
            kind="premise",
            anchor="theorem natCast_add_mem (h",
            tokens=["∀ n : ℕ, t + n ∈ I", "h.add_one_mem"],
            question="The admissible coordinates are closed under adding one. Which proof gives closure under a two-step shift?",
            statement="∀ (I : Nat → Prop) (x : Nat), (∀ a, I a → I (a+1)) → I x → I (x+2)",
            choices=[
                "intro I x h hx\nexact h (x+1) (h x hx)",
                "intro I x h hx\nexact h x hx",
                "intro I x h hx\nexact h (x+2) hx",
                "intro I x h hx\nexact hx",
            ],
            scope="The natural-coordinate specialization for n=2 iterates the source's single-step closure hypothesis twice.",
        ),
        dict(
            kind="counterexample",
            anchor="theorem abelFracIterate_add (h",
            tokens=["hs : ψ x + s ∈ I", "hst : ψ x + (s + t) ∈ I"],
            question="Starting at zero in the nonnegative coordinate interval, exhibit two signed shifts whose total is admissible even though the first shift leaves the interval.",
            statement="∃ s t : Int, 0 ≤ s+t ∧ s < 0 ∧ 0 < t",
            choices=[
                "exact ⟨-2, 2, by decide⟩",
                "exact ⟨2, -2, by decide⟩",
                "exact ⟨-3, 2, by decide⟩",
                "exact ⟨0, 2, by decide⟩",
            ],
            scope="For the interval [0,∞) and integral shifts, membership of the final point alone need not give membership of the intermediate point in Abel's conditional composition law.",
        ),
    ],
    "euclid": [
        dict(
            kind="premise",
            anchor="theorem nonvacuity_case_prime :",
            tokens=["euclidLcm {2, 3, 5} = 30", "euclidNumber {2, 3, 5} = 31"],
            question="For the Euclid number of 2, 3 and 5, rule out every listed input as a divisor of 31.",
            statement="∀ d : Nat, d = 2 ∨ d = 3 ∨ d = 5 → ¬ d ∣ 31",
            choices=[
                "intro d h\nrcases h with rfl | rfl | rfl <;> decide",
                "intro d h\nexact Nat.dvd_refl d",
                "intro d h\nexact h",
                "intro d h\nintro hd\nexact hd",
            ],
            scope="Check the three concrete divisibility exclusions for the source's prime example. This finite statement does not establish the general theorem on infinitely many primes.",
        ),
        dict(
            kind="counterexample",
            anchor="lemma not_dvd_add_one_of_prime",
            tokens=["(hp : Nat.Prime p)", "(hdvd : p ∣ m)", "¬ p ∣ m + 1"],
            question="If the restriction that the candidate divisor is prime is removed entirely, exhibit a common divisor of a positive number and its successor.",
            statement="∃ p m : Nat, 0 < m ∧ p ∣ m ∧ p ∣ m+1",
            choices=[
                "exact ⟨1, 12, by decide⟩",
                "exact ⟨2, 12, by decide⟩",
                "exact ⟨3, 14, by decide⟩",
                "exact ⟨0, 12, by decide⟩",
            ],
            scope="The witness one shows why an exclusion such as nondivisibility of one is needed if primality is omitted.",
        ),
    ],
    "galois": [
        dict(
            kind="premise",
            anchor="lemma cfMat_bounds {L : List ℕ}",
            tokens=["1 ≤ (cfMat L).p", "(cfMat L).q ≤ (cfMat L).p"],
            question="For the matrix of two natural partial quotients, show that the top-left continuant is at least one.",
            statement="∀ a b : Nat, 1 ≤ (pairMat a b).1",
            choices=[
                "intro a b\nchange 1 ≤ a*b+1\nomega",
                "intro a b\nexact Nat.zero_le (a*b+1)",
                "intro a b\nexact Nat.le_refl 1",
                "intro a b\nexact Nat.le_refl (a*b+1)",
            ],
            scope="The top-left bound alone follows from the explicit two-term continuant ab+1. This particular bound continues to hold if either quotient is zero.",
        ),
        dict(
            kind="counterexample",
            anchor="def IsValidPeriod (L : List ℕ)",
            tokens=["L ≠ []", "∀ a ∈ L, 1 ≤ a"],
            question="Supply a two-entry candidate period beginning with two for which at least one entry is positive but positivity of every entry fails.",
            statement="∃ a b : Nat, a = 2 ∧ (0 < a ∨ 0 < b) ∧ ¬ (1 ≤ a ∧ 1 ≤ b)",
            choices=[
                "exact ⟨2, 0, by decide⟩",
                "exact ⟨2, 1, by decide⟩",
                "exact ⟨0, 2, by decide⟩",
                "exact ⟨2, 3, by decide⟩",
            ],
            scope="Every pair already gives a nonempty list. The counterexample isolates the universal positivity requirement in the source predicate.",
        ),
    ],
    "laisant": [
        dict(
            kind="premise",
            anchor="lemma areaFunc_deriv_deriv_eq {S",
            tokens=["areaFunc (deriv (deriv S)) x", "deriv S x - deriv S 0"],
            question="The area of the second derivative is the endpoint derivative minus the derivative at zero. Use the prescribed zero initial derivative to recover the endpoint derivative.",
            statement="∀ d0 dx area : Int, d0 = 0 → area = dx-d0 → area = dx",
            choices=[
                "intro d0 dx area h0 hA\nomega",
                "intro d0 dx area h0 hA\nexact hA",
                "intro d0 dx area h0 hA\nexact h0",
                "intro d0 dx area h0 hA\nrfl",
            ],
            scope="Treat the integral identity as the supplied equality on integer endpoint data; verify its normalization consequence without proving a real integration theorem.",
        ),
        dict(
            kind="counterexample",
            anchor="lemma momentFunc_deriv_deriv_eq {S",
            tokens=["momentFunc (deriv (deriv S)) x", "x * deriv S x - S x + S 0"],
            question="For a constant interpolant c, its derivative vanishes. Give c for which including the initial value makes the first-moment expression zero while omitting it gives minus five.",
            statement="∃ c : Int, 0-c+c = 0 ∧ 0-c = -5",
            choices=[
                "exact ⟨5, by decide⟩",
                "exact ⟨-5, by decide⟩",
                "exact ⟨0, by decide⟩",
                "exact ⟨1, by decide⟩",
            ],
            scope="The constant-five instance of the boundary expression isolates the S(0) term in Laisant's first-moment identity.",
        ),
    ],
}


LONG = {
    "euclid": [
        dict(
            anchor="lemma euclid_ix_20_case_composite (S",
            fidelity_tokens=["g ∣ euclidNumber S", "g ∉ S", "∀ p ∈ insert g S, Nat.Prime p"],
            concept=(
                "Extract a nonunit divisor of a common multiple's successor satisfying the "
                "desired property. Show the divisor was absent from the original collection, "
                "then prove that the enlarged collection still has the property everywhere."
            ),
            scope=(
                "Represent membership and the desired prime property by predicates. Supply "
                "the source's prime-factor existence as a witness with lower bound two, and "
                "supply the common-multiple property. Prove exclusion and preservation "
                "under insertion. The finite cardinality calculation is outside this slice."
            ),
            statement=(
                "∀ (S P : Nat → Prop) (m : Nat), (∀ p, S p → p ∣ m) → "
                "(∀ p, S p → P p) → (∃ g, P g ∧ 1 < g ∧ g ∣ m+1) → "
                "∃ g, P g ∧ g ∣ m+1 ∧ ¬ S g ∧ ∀ p, (p = g ∨ S p) → P p"
            ),
            steps=[
                "intro S P m allDiv oldProp witness",
                "obtain ⟨g, pg, gt, divNext⟩ := witness",
                "refine ⟨g, pg, divNext, ?_, ?_⟩",
                "intro mem",
                "have divM : g ∣ m := allDiv g mem",
                "have divOne : g ∣ 1 := (Nat.dvd_add_iff_right divM).mpr divNext",
                "have unit : g = 1 := Nat.eq_one_of_dvd_one divOne",
                "omega",
                "intro p h",
                "rcases h with rfl | hprev",
                "exact pg",
                "exact oldProp p hprev",
            ],
            repair_indices=[5],
            wrong_steps={
                5: [
                    "have divOne : g ∣ 1 := (Nat.dvd_add_iff_right divM).mp divNext",
                    "have divOne : g ∣ 1 := Nat.dvd_refl g",
                    "have divOne : g ∣ 1 := Nat.dvd_trans divM divNext",
                ]
            },
        )
    ],
    "auric": [
        dict(
            anchor="theorem solution_eq_sum_auricT (A",
            fidelity_tokens=["AllLeadingDetsNeZero A", "(hx : A *ᵥ x = b)", "x p =", "auricT A p"],
            concept=(
                "Recover the three solution entries from right-hand-side entries p, q, r "
                "for the upper-triangular system with rows (1,2,3), (0,1,4), (0,0,1). "
                "The first row of its inverse has coefficients (1,-2,5)."
            ),
            scope=(
                "Specialize the source's inverse solution relation to a unit upper triangular "
                "3×3 matrix with integral entries. Its leading determinants are all one. "
                "The exercise derives all three coordinates by substitution and integer "
                "arithmetic; the general determinant formula is upstream."
            ),
            statement=(
                "∀ x y z p q r : Int, p = x + 2*y + 3*z → q = y + 4*z → r = z → "
                "z = r ∧ y = q - 4*r ∧ x = p - 2*q + 5*r"
            ),
            steps=[
                "intro x y z p q r",
                "intro hp hq hr",
                "have hz : z = r := hr.symm",
                "have shifted : q = y + 4*r := by rw [← hz]; exact hq",
                "have hy : y = q - 4*r := by omega",
                "have head : p = x + 2*(q - 4*r) + 3*r := by rw [← hy, ← hz]; exact hp",
                "refine ⟨hz, ?_, ?_⟩",
                "exact hy",
                "omega",
            ],
            repair_indices=[5],
            wrong_steps={
                5: [
                    "have head : p = x + 2*(q + 4*r) + 3*r := by omega",
                    "have head : p = x + 2*(q - 4*r) - 3*r := by omega",
                    "have head : p = x + 2*(q - 3*r) + 4*r := by omega",
                ]
            },
        )
    ],
}
