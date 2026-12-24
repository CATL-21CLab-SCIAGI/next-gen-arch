"""Reviewed proof obligations derived from the licensed source declarations in the seed manifest."""

ABEL = "∀ (T : Nat → Nat → Nat) (coord : Nat → Nat) (I : Nat → Prop) (s t x : Nat), (∀ a b, coord a = coord b → a = b) → (∀ u a, I (coord a + u) → coord (T u a) = coord a + u) → I (coord x + s) → I (coord x + (s + t)) → T t (T s x) = T (s + t) x"
EUCLID = "∀ p m : Nat, (p ∣ m) → (¬ p ∣ 1) → (∀ t, p ∣ m + t → p ∣ t) → ¬ p ∣ m + 1"
FOUR = "∀ (Patch : Type) (planar color : Patch → Prop) (whole : Prop), (∀ s, planar s) → (∀ s, planar s → color s) → ((∀ s, color s) → whole) → whole"
WILSON = "∀ (p last : Nat), last = fact (p - 1) → p ∣ last + 1 → p ∣ fact (p - 1) + 1"


CASES = [
    dict(
        family="abel",
        anchor="theorem abelFracIterate_add (h",
        counter_anchor="theorem abelFracIterate_add (h",
        fidelity_tokens=[
            "hs : ψ x + s ∈ I",
            "hst : ψ x + (s + t) ∈ I",
            "abelFracIterate ψ D t (abelFracIterate ψ D s x)",
        ],
        counter_tokens=["h.injOn", "h.apply_abelFracIterate"],
        concept="For a natural-step model of Abel iteration, compose the s-step then the t-step. Use an injective coordinate and its translation law only at admissible endpoints. Both the intermediate and total translated coordinates belong to I.",
        scope="Discrete natural-coordinate proof slice. Both admissibility conditions and the order of the iterates are retained. Global coordinate injectivity is stronger than the original injectivity on D. This slice does not construct real fractional iteration.",
        preamble="",
        statement=ABEL,
        alternatives=[
            ABEL.replace("T t (T s x) = T (s + t) x", "T t (T s x) = T (s * t) x"),
            ABEL.replace("I (coord x + s) → ", ""),
            ABEL.replace("I (coord x + (s + t)) → ", ""),
        ],
        steps=[
            "intro T coord I s t x inj shift hs hst",
            "have h1 := shift s x hs",
            "have hnext : I (coord (T s x) + t) := by rw [h1, Nat.add_assoc]; exact hst",
            "apply inj",
            "rw [shift t (T s x) hnext, h1, shift (s + t) x hst, Nat.add_assoc]",
        ],
        repair_indices=[2, 3],
        wrong_steps={
            2: ["have hnext := hs", "have hnext := hst", "have hnext := h1"],
            3: ["apply shift", "apply Nat.succ.inj", "exact hnext"],
        },
        premise=dict(
            question="Which hypothesis takes equality of the two coordinates back to equality of their starting points?",
            statement="∀ (f : Nat → Nat) (a b : Nat), (∀ x y, f x = f y → x = y) → f a = f b → a = b",
            choices=[
                "intro f a b inj eq; exact inj a b eq",
                "intro f a b inj eq; exact eq",
                "intro f a b inj eq; exact inj b a eq.symm",
                "intro f a b inj eq; rfl",
            ],
        ),
        counter=dict(
            question="Refute the claim that equality of coordinates forces equality of inputs for every coordinate map. Exhibit different naturals mapped to the same value.",
            statement="∃ (f : Nat → Nat) (a b : Nat), a ≠ b ∧ f a = f b",
            choices=[
                "exact ⟨fun _ => 4, 1, 2, by decide⟩",
                "exact ⟨id, 1, 2, by decide⟩",
                "exact ⟨id, 2, 2, by decide⟩",
                "exact ⟨Nat.succ, 0, 1, by decide⟩",
            ],
        ),
        counter_scope="Necessity of an injectivity premise in the proof step. A constant coordinate is a counterexample to cancellation, independent of the full iteration construction.",
    ),
    dict(
        family="euclid",
        anchor="lemma not_dvd_add_one_of_prime",
        counter_anchor="theorem nonvacuity_case_composite",
        fidelity_tokens=["p ∣ m", "¬ p ∣ m + 1", "hp.not_dvd_one", "Nat.dvd_add_right"],
        counter_tokens=["= 30031", "Nat.Prime 59", "59 ∣ euclidNumber"],
        concept="In Euclid’s exclusion step a prime factor of a common multiple cannot divide its successor. With the nondivisibility of one and the cancellation law for the multiple supplied as hypotheses, prove that nondivisibility.",
        scope="Uses exactly the two divisibility facts used in the source proof as hypotheses; primality and the cancellation lemma are not re-established here.",
        preamble="",
        statement=EUCLID,
        alternatives=[
            EUCLID.replace("¬ p ∣ m + 1", "p ∣ m + 1"),
            EUCLID.replace("¬ p ∣ m + 1", "¬ p ∣ m + 2"),
            EUCLID.replace("p ∣ m + t → p ∣ t", "p ∣ t → p ∣ m + t"),
        ],
        steps=[
            "intro p m hm hOne cancel",
            "intro hSucc",
            "have hd := cancel 1 hSucc",
            "apply hOne",
            "exact hd",
        ],
        repair_indices=[2, 3],
        wrong_steps={
            2: ["have hd := hm", "have hd := hSucc", "have hd := cancel m hm"],
            3: ["apply hm", "apply cancel", "exact hSucc"],
        },
        premise=dict(
            question="For the successor contradiction, extract the divisor of one using the supplied cancellation lemma.",
            statement="∀ p m : Nat, (∀ t, p ∣ m + t → p ∣ t) → p ∣ m + 1 → p ∣ 1",
            choices=[
                "intro p m cancel hs; exact cancel 1 hs",
                "intro p m cancel hs; exact hs",
                "intro p m cancel hs; exact cancel m hs",
                "intro p m cancel hs; exact Nat.dvd_refl p",
            ],
        ),
        counter=dict(
            question="The Euclid number 30031 need not be prime. Select a proper factor and cofactor as a witness.",
            statement="∃ a b : Nat, 1 < a ∧ 1 < b ∧ a * b = 30031",
            choices=[
                "exact ⟨59, 509, by decide⟩",
                "exact ⟨1, 30031, by decide⟩",
                "exact ⟨59, 508, by decide⟩",
                "exact ⟨13, 2310, by decide⟩",
            ],
        ),
        counter_scope="Concrete composite Euclid number from the public formalization. The witness proves factorization of 30031 rather than the general infinitude theorem.",
    ),
    dict(
        family="four-color",
        anchor="theorem IsWagnerPlanar.colorable_four_general",
        counter_anchor="theorem not_colorable_four_completeGraph_fin5",
        fidelity_tokens=[
            "colorable_of_forall_finite_induce",
            "IsWagnerPlanar.colorable_four (",
            "hG.of_isMinor",
        ],
        counter_tokens=[
            "chromaticNumber_completeGraph_fin5",
            "not_colorable_four_completeGraph_fin5",
        ],
        concept="Use compactness to color the whole graph. Every finite induced patch inherits planarity; an explicitly supplied finite Four Color Theorem turns each such planarity proof into a four-coloring.",
        scope="Logical specialization of the dependency structure of the generalization. Patch planarity, finite Four Color and compactness are explicit parameters. The standalone exercise does not implement graph minors or discharge the finite Four Color Theorem.",
        preamble="",
        statement=FOUR,
        alternatives=[
            FOUR.replace("planar s → color s", "color s → planar s"),
            FOUR.replace("(∀ s, planar s) → ", "(∃ s, planar s) → "),
            FOUR.replace("(∀ s, color s) → whole", "whole → (∀ s, color s)"),
        ],
        steps=[
            "intro Patch planar color whole inherit finiteFour compact",
            "apply compact",
            "intro s",
            "apply finiteFour s",
            "exact inherit s",
        ],
        repair_indices=[1, 3],
        wrong_steps={
            1: ["apply finiteFour", "apply inherit", "exact whole"],
            3: ["apply inherit", "apply compact", "exact finiteFour"],
        },
        premise=dict(
            question="Which input proves a four-coloring for this individual induced patch?",
            statement="∀ (P C : Prop), P → (P → C) → C",
            choices=[
                "intro P C hp finiteFour; exact finiteFour hp",
                "intro P C hp finiteFour; exact hp",
                "intro P C hp finiteFour; exact finiteFour",
                "intro P C hp finiteFour; exact True.intro",
            ],
        ),
        counter=dict(
            question="A palette of four natural-number labels is 0,1,2,3. To reject the identity assignment as a four-coloring of the five labeled vertices, exhibit a vertex label below five and outside that palette.",
            statement="∃ v : Nat, v < 5 ∧ ¬ v < 4",
            choices=[
                "exact ⟨4, by decide⟩",
                "exact ⟨3, by decide⟩",
                "exact ⟨5, by decide⟩",
                "exact ⟨0, by decide⟩",
            ],
        ),
        counter_scope="Witness invalidates the specified identity coloring only. It does not prove that every coloring of K5 fails. The source sharpness lemma is in the standard-axioms section.",
    ),
    dict(
        family="wilson",
        anchor="theorem corollary_1_wilson",
        counter_anchor="theorem corollary_1_wilson",
        fidelity_tokens=["n.Prime", "n ∣ (n - 1)! + 1", "corollary_3_last", "theorem_4_part2"],
        counter_tokens=["hn : n.Prime", "n ∣ (n - 1)! + 1"],
        concept="In Lagrange’s proof of Wilson’s theorem, replace the last coefficient in a divisibility result by its factorial value. Preserve divisibility by p and the added one.",
        scope="The upstream prime-dependent coefficient lemmas are supplied as hypotheses; this proves their substitution step. The locally defined factorial obeys the standard natural factorial recursion.",
        preamble="def fact : Nat → Nat\n  | 0 => 1\n  | n + 1 => (n + 1) * fact n",
        statement=WILSON,
        alternatives=[
            WILSON.replace("p ∣ fact (p - 1) + 1", "p ∣ fact (p - 1)"),
            WILSON.replace("p ∣ fact (p - 1) + 1", "fact (p - 1) + 1 ∣ p"),
            WILSON.replace("p ∣ last + 1 →", "p ∣ last →"),
        ],
        steps=[
            "intro p last hcoef hdiv",
            "have eqSum : last + 1 = fact (p - 1) + 1 := congrArg (fun k : Nat => k + 1) hcoef",
            "have transfer : (p ∣ last + 1) = (p ∣ fact (p - 1) + 1) := congrArg (fun k : Nat => p ∣ k) eqSum",
            "rw [← transfer]",
            "exact hdiv",
        ],
        repair_indices=[1, 3],
        wrong_steps={
            1: ["have eqSum := hcoef", "have eqSum := hdiv", "have eqSum := hcoef.symm"],
            3: ["rw [transfer]", "exact eqSum", "apply hcoef"],
        },
        premise=dict(
            question="Pick the equality transport that keeps the added one on both sides of the coefficient identity.",
            statement="∀ c f : Nat, c = f → c + 1 = f + 1",
            choices=[
                "intro c f h; exact congrArg Nat.succ h",
                "intro c f h; exact h.symm",
                "intro c f h; exact Nat.succ.inj h",
                "intro c f h; rfl",
            ],
        ),
        counter=dict(
            question="Disprove the assertion that Wilson divisibility holds for every n greater than one, even composites.",
            statement="∃ n : Nat, 1 < n ∧ ¬ n ∣ fact (n - 1) + 1",
            choices=[
                "exact ⟨4, by decide⟩",
                "exact ⟨2, by decide⟩",
                "exact ⟨3, by decide⟩",
                "exact ⟨5, by decide⟩",
            ],
        ),
        counter_scope="The witness n=4 shows why the primality hypothesis cannot simply be dropped from the forward implication.",
    ),
]
