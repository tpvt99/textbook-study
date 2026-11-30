# Learning Science Foundations for the Textbook Study System

> Purpose: record *why* the study system is designed the way it is. Every design rule in
> `docs/system-design.md` should trace back to a principle here.
> Scope: self-study of hard, cumulative material (math, theory, science) from textbooks,
> with Claude acting as tutor.
>
> Last updated: 2026-11-30

## How to read the evidence labels

| Label | Meaning |
|---|---|
| **[V]** | Verified: I looked this source up during research (Nov 2026), and the claim matches what the source or its official summary says. |
| **[M]** | Well-established, but cited from memory. Check the original before quoting exact numbers. |
| **[U]** | Reported by secondary sources; numbers not yet checked against the primary paper. |

---

## 1. Summary: the principles in one table

| # | Principle | Strength of evidence | What it means for the system |
|---|---|---|---|
| P1 | Retrieval practice (testing yourself) | Very strong | Most study time is spent *answering*, not rereading. |
| P2 | Spaced (distributed) practice | Very strong | A scheduler (FSRS) decides when each item is reviewed. |
| P3 | Interleaving | Moderate to strong; long-term size debated | Review sessions mix topics and problem types. |
| P4 | Worked examples → faded → independent | Strong (for novices) | New topics start with full worked solutions, then steps are removed one at a time. |
| P5 | Expertise reversal | Strong | Once a topic is mastered, scaffolding is dropped. |
| P6 | Self-explanation and generation | Strong | You explain *why* each step holds and attempt a derivation before seeing it. |
| P7 | Pretesting / prequestions | Moderate | Each lesson opens with a question you can't fully answer yet. |
| P8 | Mastery learning over a prerequisite graph | Strong | A topic unlocks only after its prerequisites are passed. |
| P9 | Feedback: prompt, specific, aimed at the error | Strong | The tutor diagnoses the error first and gives the answer last. |
| P10 | Guardrails on AI help | Strong (RCT) | No answers before a real attempt; hints come in levels. |
| P11 | Metacognitive calibration | Moderate | You rate your confidence; the system compares it with how you actually did. |
| P12 | Motivation: autonomy, competence, planning | Moderate | Visible progress, a fixed schedule, if-then study plans, streaks. |

---

## 2. Core memory principles

### P1. Retrieval practice (the testing effect)
- **Claim:** Pulling information out of memory strengthens it more than rereading it again.
- **Evidence:**
  - Dunlosky, Rawson, Marsh, Nathan & Willingham (2013), *Psychological Science in the Public Interest* 14(1), 4–58, doi:10.1177/1529100612453266. **[V]** Of ten common study techniques, only *practice testing* and *distributed practice* received a "high utility" rating. The benefit held across ages, ability levels and kinds of test. *Rereading* and *highlighting* were rated low utility.
  - Roediger & Karpicke (2006), "Test-enhanced learning", *Psychological Science*. **[M]** On a test one week later, students who had practised recalling a text beat students who had reread it, even though the rereaders *felt* more confident.
  - Karpicke & Blunt (2011), *Science*. **[M]** Retrieval practice beat concept mapping, even on tests that asked students to draw concept maps.
- **Design implications:**
  - A session is mostly questions. Reading is short and always followed by recall.
  - Cards ask for *reconstruction* ("State the KKT conditions and say what each one means"), not recognition.
  - For math, "retrieval" includes re-deriving a short result and re-solving a problem type, not only recalling definitions.

### P2. Spaced practice
- **Claim:** The same total study time leads to much better long-term memory when it is spread out than when it is crammed.
- **Evidence:**
  - Dunlosky et al. (2013). **[V]** Rated high utility.
  - Cepeda et al. (2006), meta-analysis in *Psychological Bulletin*; Cepeda et al. (2008), *Psychological Science*. **[M]** The best gap between study sessions grows with how long you need to remember. A rule of thumb: the gap should be roughly 10–20% of the time until the test.
  - **FSRS** (Free Spaced Repetition Scheduler), open-spaced-repetition. **[V]** An open-source algorithm built on the Difficulty–Stability–Retrievability (DSR) memory model, which comes from SuperMemo's author. It has been built into Anki since version 23.10. Implementations exist in many languages, including `py-fsrs`. **[U]** A benchmark on about 1.7 billion reviews reports a much lower prediction error (log loss) for FSRS than for SM-2, the older algorithm most other tools still use. Check the official benchmark repository before quoting the figures.
- **Design implications:**
  - Use FSRS, not SM-2 or fixed intervals, with a target retention of about 0.9 (adjustable).
  - Every reviewable item is a card in one database, so the scheduler can work across all books.

### P2b. Spacing in a hierarchy of topics (math is not independent flashcards)
- **Claim:** In cumulative subjects, practising an advanced topic implicitly reviews the topics it depends on.
- **Evidence:** Skycak, *The Math Academy Way* (working draft, 2025), and his essay on Hierarchical Spaced Repetition (HSRS) and Fractional Implicit Repetition (FIRe). **[V]**
  - Ordinary spaced repetition algorithms assume flashcards are independent of each other.
  - In FIRe, credit for a successful review flows *down* the knowledge graph to the prerequisites. A failure sends a penalty *up* to the topics that depend on the one you missed.
  - Math Academy also uses its knowledge graph to estimate what a student already knows with as few diagnostic questions as possible.
- **Design implications:**
  - Keep a prerequisite graph for each book.
  - When you pass a problem on topic *T*, also give partial review credit to *T*'s prerequisites. This saves review time: fewer separate reviews of basic material.
  - When you fail, check the prerequisites to find the gap that actually caused it.

### P3. Interleaving
- **Claim:** Mixing problem types, so that consecutive problems need different methods, trains you to *choose* the method, not only to carry it out.
- **Evidence:**
  - Rohrer, Dedrick & Stershic (2015). **[V]** Interleaved practice beat blocked practice on both an immediate test (d ≈ 0.42) and a delayed test (d ≈ 0.79).
  - Rohrer et al. (2019), a randomized trial in 54 seventh-grade math classes. **[V]** Interleaved practice substantially improved test scores.
  - **Caveat:** an NBER working paper (w31853) on school-year data. **[V]** It found a short-term gain of about 0.28 SD, but about 0.03 SD on the cumulative end-of-year test. The size of the long-term effect is debated.
  - Kornell & Bjork (2008). **[M]** Mixing examples helps people learn categories, even though learners believe blocking works better.
- **Design implications:**
  - Practise a new topic in a block at first (just after the worked examples). From then on, review is always mixed.
  - Mixed problem sets deliberately put look-alike problems side by side, e.g. "Is this an LP, an SOCP or an SDP?" or "Which duality trick applies?"

---

## 3. Learning hard material: managing cognitive load

### P4. Worked examples, then fading
- **Claim:** Beginners learn more from studying worked solutions than from solving problems unaided, because unaided search uses up working memory.
- **Evidence:**
  - Sweller's cognitive load theory and the worked-example effect; Sweller & Cooper (1985). **[M]**
  - Renkl & Atkinson (2003), on faded worked examples. **[M]** Removing solution steps one at a time ("backward fading") makes a smooth transition from studying examples to solving problems.
- **Design implications:** Each new topic follows this ladder:
  1. A full worked example, with each step explained.
  2. The same type of problem with the last step left blank.
  3. Then the last two steps blank, and so on.
  4. A new problem solved independently.

### P5. Expertise reversal
- **Claim:** Guidance that helps beginners hurts once you are competent: reading redundant explanations costs effort that no longer pays off.
- **Evidence:** Kalyuga, Ayres, Chandler & Sweller (2003), *Educational Psychologist*. **[M]**
- **Design implications:** The amount of scaffolding depends on the mastery state of each topic. Mastered topics get bare problems, harder variants and proofs.

### Tension worth knowing: productive failure
- Kapur (2008, 2016). **[M]** On *conceptual* topics, trying a problem *before* being taught the method can improve deep understanding, even though you usually fail the attempt.
- **Reconciliation used here:** each lesson opens with a short attempt that is allowed to fail (P7). Then comes the worked example (P4). The attempt is time-boxed (5–10 minutes) and not graded.

### P6. Self-explanation and generation
- **Claim:** Explaining to yourself *why* each step follows, and producing content rather than reading it, deepens understanding.
- **Evidence:**
  - Chi, Bassok, Lewis, Reimann & Glaser (1989). **[M]** The best physics students explained worked examples to themselves.
  - Chi & Wylie (2014), the ICAP framework. **[M]** Learning improves from Passive to Active to Constructive to Interactive activities.
  - Dunlosky et al. (2013). **[V]** Rated self-explanation and elaborative interrogation ("why is this true?") moderate utility.
- **Design implications:**
  - After a worked example, the tutor asks "Why is this step valid?" at 1–2 chosen steps.
  - Proof cards: "Prove that the intersection of convex sets is convex", graded against a rubric, not by exact wording.
  - "Teach it back": at the end of a chapter you write a short explanation, and Claude critiques it.

### P7. Pretesting
- **Claim:** Trying to answer a question *before* studying the material improves learning of that material, even when your attempt is wrong.
- **Evidence:** Richland, Kornell & Kao (2009). **[M]**
- **Design implications:** Each lesson starts with 1–3 prequestions. Your answers are kept and revisited at the end of the lesson.

---

## 4. Tutoring and mastery

### P8. Mastery learning
- **Claim:** Learners do much better when each unit must be mastered before moving on, with corrective work for whatever they missed.
- **Evidence:**
  - Bloom (1984), "The 2 Sigma Problem". **[V]** (via summaries) One-to-one tutoring was reported at about +2 SD, and group mastery learning at about +1 SD.
  - **Caveat:** Education Next's review, "Two-Sigma Tutoring: Separating Science Fiction from Science Fact". **[V]** The 2-sigma figure is rarely reproduced; among 65 tutoring studies reviewed, only one reported an effect that large. A 2020 meta-analysis (Nickow, Oreopoulos & Quan) found an average tutoring effect of about 0.37 SD. That is still large, but it is not 2 SD.
  - VanLehn (2011), *Educational Psychologist*. **[M]** Tutoring software that gives feedback at each solution step came close to human tutoring (roughly d ≈ 0.76 versus 0.79).
- **Design implications:**
  - Each topic has a mastery gate: for example, 2 of 3 fresh problems correct with no hints, spread over at least 2 sessions.
  - When you fail a gate, you get corrective work aimed at the specific error. Simply repeating the same material is not enough.
  - Feedback is given per step, not only on the final answer.

### P9. Feedback
- **Claim:** Feedback works best when it is about the task and the method you used. Praise or general comments do little.
- **Evidence:**
  - Hattie & Timperley (2007). **[M]**
  - Butterfield & Metcalfe (2001), the hypercorrection effect. **[M]** Errors made with *high* confidence are corrected and remembered especially well once you get feedback.
- **Design implications:**
  - The tutor names *which* step went wrong and why.
  - You rate your confidence before seeing feedback. Confident errors are flagged for quicker re-review.

### P10. Guardrails on AI tutoring (critical)
- **Claim:** Unrestricted AI help raises performance during practice but can *lower* real learning.
- **Evidence:**
  - Bastani et al. (2025), "Generative AI without guardrails can harm learning: Evidence from high school mathematics", *PNAS* 122. **[V]** This was a field experiment with nearly 1,000 students.
    - Students with a plain GPT-4 chat interface did **48%** better on practice problems but **17%** *worse* on the exam taken without the AI.
    - A version with safeguards built into its prompts ("GPT Tutor") raised practice scores by **127%**, and the exam harm went away (exam scores were about equal to the control group).
    - Students in that group also *overestimated* how much they had learned.
  - Kestin, Miller et al. (2025), *Scientific Reports*. **[V]** (that the study exists and its design) A randomized trial in a Harvard physics course: an AI tutor built around Socratic questioning, step-by-step support and limiting cognitive load outperformed an active-learning class. **[U]** "About 2× learning per hour" and the reported effect sizes have not been checked against the paper.
- **Design implications:**
  - **Hard rule:** the tutor never gives a full solution before you have made an attempt.
  - Help comes in levels: a nudge → a hint → the key idea → a partial step → the full solution. Each level you use is logged and lowers the grade for that review.
  - Only performance *without* AI help counts toward mastery gates.
  - Because learners overestimate what they know (Bastani), progress is measured by delayed tests without help, not by how a session felt.

---

## 5. Metacognition and motivation

### P11. Calibration
- **Claim:** Learners routinely misjudge their own learning. Fluent rereading *feels* like learning; effortful retrieval *feels* like failing (Bjork's "desirable difficulties").
- **Evidence:**
  - Bjork & Bjork (2011), "Making things hard on yourself, but in a good way". **[M]**
  - Bastani et al. (2025). **[V]** (overestimation, above)
- **Design implications:**
  - Confidence rating before each answer.
  - A calibration chart on the dashboard: how confident you were versus how often you were right.
  - The dashboard explains that a 70–85% success rate during sessions is healthy, and that 100% means the material is too easy.

### P12. Motivation and consistency
- **Claim:** People keep studying when they feel autonomy, competence and connection, and when they plan concretely.
- **Evidence:**
  - Ryan & Deci (2000), self-determination theory. **[M]**
  - Gollwitzer (1999), implementation intentions. **[M]** Concrete "if it is X, then I do Y" plans markedly increase how often people follow through on goals.
- **Design implications:**
  - **Competence:** a visible map of mastered topics, measured progress through the book, and "you can now solve X" milestones.
  - **Autonomy:** you choose the weekly time budget and between optional deeper exercises.
  - **Planning:** a fixed weekly schedule with sessions on your calendar ("At 7pm Mon/Wed/Fri I run `/study`"). Short sessions on low-energy days are allowed ("review only, 15 minutes").
  - A streak counts *days with any review done*, so a short day doesn't break it. Missed days shrink the next session's load gracefully instead of piling up a backlog.

---

## 6. From principles to the session loop

The standard `/study` session (about 45–60 minutes), with the principles it applies:

| Step | Activity | Principles |
|---|---|---|
| 0 | Plan check: time available today, which items are due | P12 |
| 1 | **Mixed review** of due cards and problems across topics (and across books) | P1, P2, P2b, P3, P11 |
| 2 | **Prequestion** on today's new topic | P7, productive failure |
| 3 | **Short reading**: the relevant textbook section (Claude points to pages, it doesn't paraphrase everything) | — |
| 4 | **Worked example → faded steps → own problem**, with "why?" prompts | P4, P6 |
| 5 | **Programming exercise** (e.g. CVXPY) with automated tests | P1, P6 (generation), application |
| 6 | **Exit quiz** without help; results update mastery and create new cards | P1, P8, P10 |
| 7 | **Log**: errors, confidence versus accuracy, next session's plan | P9, P11, P12 |

Separate weekly and chapter-end activities:
- **Weekly:** a mixed problem set drawn from everything learned so far (cumulative, P3).
- **Chapter end:** a teach-back write-up (P6) and a mastery test on the chapter's topics (P8).

---

## 7. Anti-patterns the system avoids

| Anti-pattern | Why it's harmful | Source |
|---|---|---|
| Rereading or highlighting as the main study activity | Rated low utility | Dunlosky 2013 [V] |
| Asking the AI for the solution straight away | Practice gains, exam losses | Bastani 2025 [V] |
| Practising one problem type per session | Never trains choosing the method | Rohrer [V] |
| Fixed "review on day 1, 7, 30" schedules | Ignores individual memory differences; FSRS fits each item | FSRS [V] |
| Judging progress by how a session felt | Learners are poorly calibrated | Bjork [M], Bastani [V] |
| Moving to the next chapter with shaky prerequisites | Gaps compound in cumulative subjects | Bloom [V], Skycak [V] |

---

## 8. Reference list

**Verified during research (Nov 2026)**
- Dunlosky, J., Rawson, K. A., Marsh, E. J., Nathan, M. J., & Willingham, D. T. (2013). Improving students' learning with effective learning techniques. *Psychological Science in the Public Interest, 14*(1), 4–58. https://doi.org/10.1177/1529100612453266 · [APS summary](https://psychologicalscience.org/?p=81837) · [AFT article](https://www.aft.org/ae/fall2013/dunlosky)
- Bastani, H., et al. (2025). Generative AI without guardrails can harm learning: Evidence from high school mathematics. *PNAS, 122*. [SSRN preprint](https://papers.ssrn.com/abstract=4895486) · [Wharton summary](https://knowledge.wharton.upenn.edu/article/without-guardrails-generative-ai-can-harm-education)
- Rohrer, D., & Hartwig, M. Spaced and interleaved mathematics practice. [PDF](https://www.unh.edu/teaching-learning-resource-hub/sites/default/files/media/2023-06/itow-spaced-and-interleaved-mathematics-practice-rohrer-hartwig.pdf) · [Rohrer et al. 2019 RCT](https://Www.Gwern.net/doc/psychology/spaced-repetition/2019-rohrer.pdf) · [NBER w31853](https://nber.org/system/files/working_papers/w31853/w31853.pdf)
- Kestin, G., Miller, K., et al. (2025). AI tutoring vs. active learning, *Scientific Reports* (effect sizes unverified). [Summary of recent AI tutoring studies](https://www.lesswrong.com/posts/bs3yj8vLDKNnoa95m/five-recent-ai-tutoring-studies)
- Education Next. Two-Sigma Tutoring: Separating Science Fiction from Science Fact. [Link](https://www.educationnext.org/two-sigma-tutoring-separating-science-fiction-from-science/)
- Skycak, J. *The Math Academy Way* (working draft). [PDF](https://www.justinmath.com/files/the-math-academy-way.pdf) · [Hierarchical Spaced Repetition essay](https://justinmath.com/individualized-spaced-repetition-in-hierarchical-knowledge-structures/) · [Math Academy: How it works](https://mathacademy.com/how-our-ai-works)
- Open Spaced Repetition, FSRS. [GitHub org](https://github.com/open-spaced-repetition) · [fsrs4anki](https://github.com/open-spaced-repetition/fsrs4anki)

**Cited from memory (verify before quoting numbers)**
- Bjork, E. L., & Bjork, R. A. (2011). Making things hard on yourself, but in a good way: Creating desirable difficulties to enhance learning.
- Bloom, B. S. (1984). The 2 sigma problem. *Educational Researcher, 13*(6), 4–16.
- Butterfield, B., & Metcalfe, J. (2001). Errors committed with high confidence are hypercorrected. *JEP: LMC*.
- Cepeda, N. J., et al. (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin*.
- Cepeda, N. J., et al. (2008). Spacing effects in learning: A temporal ridgeline of optimal retention. *Psychological Science*.
- Chi, M. T. H., et al. (1989). Self-explanations: How students study and use examples in learning to solve problems. *Cognitive Science*.
- Chi, M. T. H., & Wylie, R. (2014). The ICAP framework. *Educational Psychologist*.
- Gollwitzer, P. M. (1999). Implementation intentions. *American Psychologist*.
- Hattie, J., & Timperley, H. (2007). The power of feedback. *Review of Educational Research*.
- Kalyuga, S., Ayres, P., Chandler, P., & Sweller, J. (2003). The expertise reversal effect. *Educational Psychologist*.
- Kapur, M. (2016). Examining productive failure, productive success, unproductive failure, and unproductive success in learning. *Educational Psychologist*.
- Karpicke, J. D., & Blunt, J. R. (2011). Retrieval practice produces more learning than elaborative studying with concept mapping. *Science*.
- Kornell, N., & Bjork, R. A. (2008). Learning concepts and categories: Is spacing the "enemy of induction"? *Psychological Science*.
- Nickow, A., Oreopoulos, P., & Quan, V. (2020). The impressive effects of tutoring on PreK-12 learning. NBER.
- Renkl, A., & Atkinson, R. K. (2003). Structuring the transition from example study to problem solving. *Educational Psychologist*.
- Richland, L. E., Kornell, N., & Kao, L. S. (2009). The pretesting effect. *JEP: Applied*.
- Roediger, H. L., & Karpicke, J. D. (2006). Test-enhanced learning. *Psychological Science*.
- Ryan, R. M., & Deci, E. L. (2000). Self-determination theory. *American Psychologist*.
- Sweller, J., & Cooper, G. A. (1985). The use of worked examples as a substitute for problem solving in learning algebra. *Cognition and Instruction*.
- VanLehn, K. (2011). The relative effectiveness of human tutoring, intelligent tutoring systems, and other tutoring systems. *Educational Psychologist*.
