"""Std-only mathematical exercises derived from three pinned Formal Papers declarations."""

CASES = [
    {
        "family": "galois",
        "anchor": "private lemma cfMat_reverse (l : List ℕ)",
        "counter_anchor": "lemma cfMat_cons (a : ℕ) (l : List ℕ)",
        "concept": (
            "For any two natural partial quotients a and b, reversing their order in the "
            "continued-fraction matrix product transposes the matrix."
        ),
        "scope": (
            "Specialize the source list-reversal lemma to the two-term list [a,b]. "
            "Multiplication of its elementary matrices gives the four entries "
            "(ab+1,a,b,1), stored here in row-major order. Both quotients remain arbitrary."
        ),
        "preamble": (
            "def pairMat (a b : Nat) : Nat × Nat × Nat × Nat := (a*b+1,a,b,1)\n"
            "def transposePair (m : Nat × Nat × Nat × Nat) : Nat × Nat × Nat × Nat := "
            "(m.1,m.2.2.1,m.2.1,m.2.2.2)"
        ),
        "statement": "∀ a b : Nat, pairMat b a = transposePair (pairMat a b)",
        "alternatives": [
            "∀ a b : Nat, pairMat b a = pairMat a b",
            "∀ a b : Nat, pairMat b a = transposePair (pairMat b a)",
            "∀ a b : Nat, pairMat b a = (a+b+1,b,a,1)",
        ],
        "steps": [
            "intro a b",
            "unfold pairMat transposePair",
            "change (b*a+1,b,a,1) = (a*b+1,b,a,1)",
            "have h : b*a = a*b := Nat.mul_comm b a",
            "rw [h]",
        ],
        "repair_indices": [2, 3],
        "wrong_steps": {
            2: [
                "change (b*a+1,b,a,1) = (a*b+1,a,b,1)",
                "change (b*a+1,b,a,1) = (a*b,b,a,1)",
                "change (b*a+1,b,a,1) = (a+b+1,b,a,1)",
            ],
            3: [
                "have h : b*a = a*b := Nat.mul_comm a b",
                "have h : b*a = a*b := Nat.add_comm b a",
                "have h : b*a = a*b := rfl",
            ],
        },
        "premise": {
            "question": "Which lemma aligns the scalar factors in the top-left entries?",
            "statement": "∀ a b : Nat, b*a = a*b",
            "choices": [
                "intro a b\nexact Nat.mul_comm b a",
                "intro a b\nexact Nat.mul_comm a b",
                "intro a b\nexact Nat.add_comm b a",
                "intro a b\nrfl",
            ],
        },
        "counter": {
            "question": (
                "Supply a second quotient giving top-left entry seven for first quotient two "
                "such that reversing both quotients changes the matrix."
            ),
            "statement": "∃ b : Nat, (pairMat 2 b).1 = 7 ∧ pairMat 2 b ≠ pairMat b 2",
            "choices": [f"exact ⟨{b}, by decide⟩" for b in (3, 2, 4, 1)],
        },
        "counter_scope": (
            "Two applications of the source matrix recurrence give different off-diagonal "
            "entries for [2,3] and [3,2], disproving equality without transpose."
        ),
        "fidelity_tokens": ["cfMat l.reverse", "(cfMat l).transpose"],
        "counter_tokens": ["cfMat (a :: l)", "a * (cfMat l).p + (cfMat l).q"],
    },
    {
        "family": "laisant",
        "anchor": "def laisantValues {n : ℕ}",
        "counter_anchor": "theorem doubleAreaFunc_eq {f : ℝ → ℝ}",
        "concept": (
            "At one interpolation node with abscissa a, area F and first moment G, "
            "Laisant's prescribed Hermite value is y = aF − G. Given y, the moment "
            "can be recovered as aF − y."
        ),
        "scope": (
            "Keep the algebraic data transformation at one index and restrict its values "
            "to integers. The source treats real-valued indexed data and separately proves "
            "the calculus identity for continuous functions."
        ),
        "preamble": "def hermiteValue (a f g : Int) : Int := a*f-g",
        "statement": "∀ a f g y : Int, y = hermiteValue a f g → a*f-y = g",
        "alternatives": [
            "∀ a f g y : Int, y = hermiteValue a f g → a*f+y = g",
            "∀ a f g y : Int, y = hermiteValue a f g → y-a*f = g",
            "∀ a f g y : Int, y = hermiteValue a f g → a*g-y = f",
        ],
        "steps": [
            "intro a f g y",
            "intro h",
            "unfold hermiteValue at h",
            "rw [h]",
            "omega",
        ],
        "repair_indices": [2, 3],
        "wrong_steps": {
            2: [
                "change y = a*f+g at h",
                "change y = g-a*f at h",
                "change y = a*g-f at h",
            ],
            3: [
                "rw [← h]",
                "exact h",
                "exact Eq.symm h",
            ],
        },
        "premise": {
            "question": "Which proof recovers the product of abscissa and area by adding the moment?",
            "statement": "∀ a f g : Int, hermiteValue a f g + g = a*f",
            "choices": [
                "intro a f g\nunfold hermiteValue\nomega",
                "intro a f g\nexact Int.add_comm (hermiteValue a f g) g",
                "intro a f g\nexact Int.mul_comm a f",
                "intro a f g\nrfl",
            ],
        },
        "counter": {
            "question": "Give a moment for which abscissa three and area four yield value seven by subtraction but not by addition.",
            "statement": "∃ g : Int, hermiteValue 3 4 g = 7 ∧ 3*4+g ≠ 7",
            "choices": [f"exact ⟨{g}, by decide⟩" for g in ("5", "(-5)", "7", "0")],
        },
        "counter_scope": (
            "The concrete integer data distinguish the minus sign in the source identity "
            "from an erroneous plus sign, without constructing an interpolating function."
        ),
        "fidelity_tokens": ["Fin n → ℝ", "fun i => a i * F i - G i"],
        "counter_tokens": ["doubleAreaFunc f x =", "x * areaFunc f x - momentFunc f x"],
    },
    {
        "family": "auric",
        "anchor": "theorem thetaRhs_eq_sum (A : Matrix",
        "counter_anchor": "lemma thetaMatrix_mulVec_eq_thetaRhs (A : Matrix",
        "concept": (
            "For Auric's first transformed row with coefficients (1,2,3), the right-hand "
            "side is the dot product with three successive solution entries. Combining "
            "the first two contributions and then the third gives that row's value."
        ),
        "scope": (
            "Specialize the reciprocal sum to dimension three, row zero and coefficients "
            "(1,2,3). These are the first-row ratios of an upper triangular matrix with "
            "first row (1,2,3) and all diagonal entries one. Encode its dot product for "
            "integer solution entries; the field, determinants and general proof are upstream."
        ),
        "preamble": "def thetaRow (x y z : Int) : Int := x + 2*y + 3*z",
        "statement": "∀ x y z a b : Int, a = x + 2*y → b = a + 3*z → b = thetaRow x y z",
        "alternatives": [
            "∀ x y z a b : Int, a = x + 2*y → b = a + 3*z → b = thetaRow x x x",
            "∀ x y z a b : Int, a = x + 2*y → b = a + 3*z → b = thetaRow z y x",
            "∀ x y z a b : Int, a = x + 2*y → b = a + 3*z → b = thetaRow x y 0",
        ],
        "steps": [
            "intro x y z a b",
            "intro ha hb",
            "unfold thetaRow",
            "rw [hb]",
            "rw [ha]",
        ],
        "repair_indices": [2, 3],
        "wrong_steps": {
            2: [
                "change b = x + 2*x + 3*x",
                "change b = z + 2*y + 3*x",
                "change b = x + 2*y - 3*z",
            ],
            3: [
                "rw [← hb]",
                "exact ha",
                "exact Eq.symm hb",
            ],
        },
        "premise": {
            "question": "Which proof isolates the contribution of the last solution entry in this row?",
            "statement": "∀ x y z : Int, thetaRow x y z - thetaRow x y 0 = 3*z",
            "choices": [
                "intro x y z\nunfold thetaRow\nomega",
                "intro x y z\nexact Int.mul_comm 3 z",
                "intro x y z\nexact Int.sub_self (thetaRow x y z)",
                "intro x y z\nrfl",
            ],
        },
        "counter": {
            "question": (
                "The first two solution entries are one and two. Supply a third entry making "
                "the correct dot product fourteen, while freezing all solution indices at "
                "the first entry gives six."
            ),
            "statement": "∃ z : Int, thetaRow 1 2 z = 14 ∧ thetaRow 1 1 1 = 6 ∧ (14 : Int) ≠ 6",
            "choices": [f"exact ⟨{z}, by decide⟩" for z in (3, 1, 2, 4)],
        },
        "counter_scope": (
            "For the first row of the specialized theta matrix and solution (1,2,3), "
            "reusing x₀ in every position changes its product from 14 to 6."
        ),
        "fidelity_tokens": ["thetaRhs A b p =", "theta A p ⟨p.1 + k.1, by omega⟩ * x"],
        "counter_tokens": ["(hx : A *ᵥ x = b)", "thetaMatrix A *ᵥ x = thetaRhs A b"],
    },
]
