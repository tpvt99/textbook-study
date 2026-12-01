// A line-by-line JavaScript port of the FSRS-6 scheduler in py-fsrs (fsrs/scheduler.py), used by the
// static (browser-only) site so it schedules reviews exactly like the local Python site.
// Parity with py-fsrs is checked by tests/test_static_parity.py on fixed review sequences.
// Times are epoch milliseconds (UTC).

export const Rating = { Again: 1, Hard: 2, Good: 3, Easy: 4 };
export const State = { Learning: 1, Review: 2, Relearning: 3 };

const DEFAULT_PARAMETERS = [
  0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796,
  1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542,
];
const STABILITY_MIN = 0.001;
const MIN_DIFFICULTY = 1.0;
const MAX_DIFFICULTY = 10.0;
const FUZZ_RANGES = [
  { start: 2.5, end: 7.0, factor: 0.15 },
  { start: 7.0, end: 20.0, factor: 0.1 },
  { start: 20.0, end: Infinity, factor: 0.05 },
];
const MIN = 60 * 1000;
const DAY = 24 * 60 * MIN;

// Python's round(): round half to even (banker's rounding). Math.round would round 2.5 up to 3.
export function pyRound(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// timedelta.days: whole days, floored
const daysBetween = (later, earlier) => Math.floor((later - earlier) / DAY);

export function newCard(now, cardId = now) {
  return { card_id: cardId, state: State.Learning, step: 0, stability: null, difficulty: null, due: now, last_review: null };
}

export class Scheduler {
  constructor({ parameters = DEFAULT_PARAMETERS, desiredRetention = 0.9, learningSteps = [1 * MIN, 10 * MIN],
                relearningSteps = [10 * MIN], maximumInterval = 36500, enableFuzzing = true, random = Math.random } = {}) {
    this.w = parameters;
    this.desiredRetention = desiredRetention;
    this.learningSteps = learningSteps;
    this.relearningSteps = relearningSteps;
    this.maximumInterval = maximumInterval;
    this.enableFuzzing = enableFuzzing;
    this.random = random;
    this.DECAY = -this.w[20];
    this.FACTOR = 0.9 ** (1 / this.DECAY) - 1;
  }

  retrievability(card, now) {
    if (card.last_review == null || card.stability == null) return 0;
    const elapsed = Math.max(0, daysBetween(now, card.last_review));
    return (1 + (this.FACTOR * elapsed) / card.stability) ** this.DECAY;
  }

  review(cardIn, rating, now) {
    const card = { ...cardIn };
    const since = card.last_review != null ? daysBetween(now, card.last_review) : null;
    let interval; // ms

    if (card.state === State.Learning) {
      if (card.stability == null || card.difficulty == null) {
        card.stability = this._initialStability(rating);
        card.difficulty = this._initialDifficulty(rating, true);
      } else if (since != null && since < 1) {
        card.stability = this._shortTermStability(card.stability, rating);
        card.difficulty = this._nextDifficulty(card.difficulty, rating);
      } else {
        card.stability = this._nextStability(card.difficulty, card.stability, this.retrievability(card, now), rating);
        card.difficulty = this._nextDifficulty(card.difficulty, rating);
      }
      interval = this._stepInterval(card, rating, this.learningSteps);
    } else if (card.state === State.Review) {
      if (since != null && since < 1) card.stability = this._shortTermStability(card.stability, rating);
      else card.stability = this._nextStability(card.difficulty, card.stability, this.retrievability(card, now), rating);
      card.difficulty = this._nextDifficulty(card.difficulty, rating);
      if (rating === Rating.Again) {
        if (this.relearningSteps.length === 0) interval = this._nextInterval(card.stability) * DAY;
        else { card.state = State.Relearning; card.step = 0; interval = this.relearningSteps[0]; }
      } else {
        interval = this._nextInterval(card.stability) * DAY;
      }
    } else if (card.state === State.Relearning) {
      if (since != null && since < 1) {
        card.stability = this._shortTermStability(card.stability, rating);
        card.difficulty = this._nextDifficulty(card.difficulty, rating);
      } else {
        card.stability = this._nextStability(card.difficulty, card.stability, this.retrievability(card, now), rating);
        card.difficulty = this._nextDifficulty(card.difficulty, rating);
      }
      interval = this._stepInterval(card, rating, this.relearningSteps);
    } else {
      throw new Error(`Unknown card state: ${card.state}`);
    }

    if (this.enableFuzzing && card.state === State.Review) interval = this._fuzzed(interval);
    card.due = now + interval;
    card.last_review = now;
    return card;
  }

  // shared by Learning and Relearning: identical logic over their own step lists
  _stepInterval(card, rating, steps) {
    if (steps.length === 0 || (card.step >= steps.length && rating !== Rating.Again)) {
      card.state = State.Review; card.step = null;
      return this._nextInterval(card.stability) * DAY;
    }
    switch (rating) {
      case Rating.Again: card.step = 0; return steps[0];
      case Rating.Hard:
        if (card.step === 0 && steps.length === 1) return steps[0] * 1.5;
        if (card.step === 0 && steps.length >= 2) return (steps[0] + steps[1]) / 2;
        return steps[card.step];
      case Rating.Good:
        if (card.step + 1 === steps.length) {
          card.state = State.Review; card.step = null;
          return this._nextInterval(card.stability) * DAY;
        }
        card.step += 1;
        return steps[card.step];
      case Rating.Easy:
        card.state = State.Review; card.step = null;
        return this._nextInterval(card.stability) * DAY;
      default: throw new Error(`Unknown rating: ${rating}`);
    }
  }

  _clampD(d) { return Math.min(Math.max(d, MIN_DIFFICULTY), MAX_DIFFICULTY); }
  _clampS(s) { return Math.max(s, STABILITY_MIN); }
  _initialStability(r) { return this._clampS(this.w[r - 1]); }
  _initialDifficulty(r, clamp) {
    const d = this.w[4] - Math.E ** (this.w[5] * (r - 1)) + 1;
    return clamp ? this._clampD(d) : d;
  }
  _nextInterval(s) {
    let i = (s / this.FACTOR) * (this.desiredRetention ** (1 / this.DECAY) - 1);
    i = pyRound(i);
    return Math.min(Math.max(i, 1), this.maximumInterval);
  }
  _shortTermStability(s, r) {
    let inc = Math.E ** (this.w[17] * (r - 3 + this.w[18])) * s ** -this.w[19];
    if (r !== Rating.Again) inc = Math.max(inc, 1.0);
    return this._clampS(s * inc);
  }
  _nextDifficulty(d, r) {
    const arg1 = this._initialDifficulty(Rating.Easy, false);
    const delta = -(this.w[6] * (r - 3));
    const arg2 = d + ((10.0 - d) * delta) / 9.0;
    return this._clampD(this.w[7] * arg1 + (1 - this.w[7]) * arg2);
  }
  _nextStability(d, s, R, r) {
    const next = r === Rating.Again ? this._forgetStability(d, s, R) : this._recallStability(d, s, R, r);
    return this._clampS(next);
  }
  _forgetStability(d, s, R) {
    const longTerm = this.w[11] * d ** -this.w[12] * ((s + 1) ** this.w[13] - 1) * Math.E ** ((1 - R) * this.w[14]);
    const shortTerm = s / Math.E ** (this.w[17] * this.w[18]);
    return Math.min(longTerm, shortTerm);
  }
  _recallStability(d, s, R, r) {
    const hard = r === Rating.Hard ? this.w[15] : 1;
    const easy = r === Rating.Easy ? this.w[16] : 1;
    return s * (1 + Math.E ** this.w[8] * (11 - d) * s ** -this.w[9] * (Math.E ** ((1 - R) * this.w[10]) - 1) * hard * easy);
  }
  _fuzzed(interval) {
    const days = Math.floor(interval / DAY);
    if (days < 2.5) return interval;
    let delta = 1.0;
    for (const fr of FUZZ_RANGES) delta += fr.factor * Math.max(Math.min(days, fr.end) - fr.start, 0.0);
    let minI = pyRound(days - delta), maxI = pyRound(days + delta);
    minI = Math.max(2, minI); maxI = Math.min(maxI, this.maximumInterval); minI = Math.min(minI, maxI);
    const fuzzedDays = Math.min(Math.floor(this.random() * (maxI - minI + 1) + minI), this.maximumInterval);
    return fuzzedDays * DAY;
  }
}
