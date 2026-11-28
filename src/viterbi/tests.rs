use super::*;
use bio::stats::LogProb;
use bio::stats::hmm::discrete_emission::Model as BioModel;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const NEG: f64 = f64::NEG_INFINITY;

/// A random model in log space plus the same model as bio's `discrete_emission::Model`.
struct Case {
    n: usize,
    m: usize,
    trans: Vec<f64>,
    emit: Vec<f64>,
    init: Vec<f64>,
}

impl Case {
    fn ours(&self) -> Hmm {
        Hmm::new(self.n, self.m, &self.trans, &self.emit, &self.init)
    }

    fn bio(&self) -> BioModel {
        let lp = |v: &[f64]| v.iter().map(|&x| LogProb(x)).collect::<Vec<_>>();
        BioModel::new(
            Array2::from_shape_vec((self.n, self.n), lp(&self.trans)).unwrap(),
            Array2::from_shape_vec((self.n, self.m), lp(&self.emit)).unwrap(),
            Array1::from_vec(lp(&self.init)),
        )
        .unwrap()
    }
}

/// Value styles: 0 = multiples of 0.5 (exact sums, many ties) with `-inf`; 1 = `ln` of random
/// probabilities with zeros; 2 = all equal (ties everywhere); 3 = arbitrary reals incl. positive.
fn value(rng: &mut StdRng, style: u32, p_zero: f64) -> f64 {
    if rng.random_bool(p_zero) {
        return NEG;
    }
    match style {
        0 => rng.random_range(-8i32..=2) as f64 * 0.5,
        1 => rng.random_range(1e-9f64..=1.0).ln(),
        2 => -0.75,
        _ => rng.random_range(-30.0..3.0),
    }
}

fn random_case(rng: &mut StdRng, n: usize, m: usize, style: u32, p_zero: f64) -> Case {
    let mut v = |k: usize| (0..k).map(|_| value(rng, style, p_zero)).collect::<Vec<_>>();
    Case { n, m, trans: v(n * n), emit: v(n * m), init: v(n) }
}

fn check(case: &Case, obs: &[usize]) {
    let (bio_path, bio_score) = bio::stats::hmm::viterbi(&case.bio(), obs);
    let bio_path: Vec<usize> = bio_path.iter().map(|s| s.0).collect();
    let hmm = case.ours();
    let ctx = || format!("n={} m={} T={} obs={obs:?}", case.n, case.m, obs.len());
    let (p, s) = viterbi(&hmm, obs);
    assert_eq!(p, bio_path, "path, {}", ctx());
    assert_eq!(s.to_bits(), bio_score.0.to_bits(), "score {s} vs {}, {}", bio_score.0, ctx());
    let t = obs.len();
    for seg in [1, 2, 3, 7, t.max(1), t + 5, default_segment(case.n, t)] {
        let (p, s) = viterbi_checkpointed_with(&hmm, obs, seg);
        assert_eq!(p, bio_path, "checkpointed seg={seg} path, {}", ctx());
        assert_eq!(s.to_bits(), bio_score.0.to_bits(), "checkpointed seg={seg}, {}", ctx());
    }
    let (p, s) = viterbi_checkpointed(&hmm, obs);
    assert_eq!((p, s.to_bits()), (bio_path, bio_score.0.to_bits()), "default checkpoint, {}", ctx());
}

#[test]
fn randomized_vs_bio() {
    let mut rng = StdRng::seed_from_u64(0x5eed_7e4b);
    for iter in 0..3000 {
        let n = [1, 1, 2, 2, 3, 4, 5, 8, 13, 31][iter % 10];
        let m = rng.random_range(1..=5);
        let style = (iter / 10 % 4) as u32;
        let p_zero = [0.0, 0.1, 0.4, 0.8][iter / 40 % 4];
        let case = random_case(&mut rng, n, m, style, p_zero);
        let t = match iter % 7 {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => rng.random_range(3..200),
        };
        let obs: Vec<usize> = (0..t).map(|_| rng.random_range(0..m)).collect();
        check(&case, &obs);
    }
}

#[test]
fn wide_states_u16_vs_bio() {
    let mut rng = StdRng::seed_from_u64(42);
    for (style, p_zero) in [(0, 0.3), (1, 0.05), (2, 0.0)] {
        let case = random_case(&mut rng, 300, 3, style, p_zero);
        let obs: Vec<usize> = (0..40).map(|_| rng.random_range(0..3)).collect();
        check(&case, &obs);
    }
}

#[test]
fn edge_cases_vs_bio() {
    // bio's documentation example (Borodovsky & Ekisheva 2006).
    let p = |v: &[f64]| v.iter().map(|x| x.ln()).collect::<Vec<_>>();
    let case = Case {
        n: 2,
        m: 4,
        trans: p(&[0.5, 0.5, 0.4, 0.6]),
        emit: p(&[0.2, 0.3, 0.3, 0.2, 0.3, 0.2, 0.2, 0.3]),
        init: p(&[0.5, 0.5]),
    };
    check(&case, &[2, 2, 1, 0, 1, 3, 2, 0, 0]);
    // Everything impossible: all rows dead, bio falls back to state n - 1 everywhere.
    let dead = Case { n: 4, m: 2, trans: vec![NEG; 16], emit: vec![NEG; 8], init: vec![NEG; 4] };
    check(&dead, &[0, 1, 1, 0, 1]);
    check(&dead, &[1]);
    // Live states whose transitions are all impossible: a live state beats a dead one even
    // though both sums are -inf.
    let mut live_no_trans = Case { n: 3, m: 1, trans: vec![NEG; 9], emit: vec![0.0; 3], init: vec![NEG, 0.0, NEG] };
    check(&live_no_trans, &[0, 0, 0]);
    live_no_trans.trans[5] = -1.0; // 1 -> 2
    check(&live_no_trans, &[0, 0, 0, 0]);
    // One observation impossible in every state mid-sequence.
    let mut rng = StdRng::seed_from_u64(7);
    let mut c = random_case(&mut rng, 5, 3, 0, 0.1);
    for s in 0..5 {
        c.emit[s * 3 + 2] = NEG;
    }
    check(&c, &[0, 1, 2, 0, 1, 0, 2, 2, 1]);
    // Signed zeros tie; the later index's own bits must survive.
    let z = Case { n: 2, m: 1, trans: vec![-0.0, 0.0, 0.0, -0.0], emit: vec![-0.0, -0.0], init: vec![-0.0, -0.0] };
    check(&z, &[0, 0, 0]);
}

#[test]
fn pred_widths_agree() {
    let mut rng = StdRng::seed_from_u64(99);
    for n in [1, 2, 17, 256] {
        let case = random_case(&mut rng, n, 4, 0, 0.3);
        let hmm = case.ours();
        let obs: Vec<usize> = (0..64).map(|_| rng.random_range(0..4)).collect();
        let a = full::<u8>(&hmm, &obs);
        assert_eq!(a, full::<u16>(&hmm, &obs));
        assert_eq!(a, full::<u32>(&hmm, &obs));
        assert_eq!(a, checkpointed::<u32>(&hmm, &obs, 5));
    }
    assert_eq!((pred_width(256), pred_width(257), pred_width(65536), pred_width(65537)), (1, 2, 2, 4));
}

#[test]
fn long_sequence_checkpointed_matches_full() {
    let mut rng = StdRng::seed_from_u64(3);
    let case = random_case(&mut rng, 6, 4, 1, 0.2);
    let hmm = case.ours();
    let obs: Vec<usize> = (0..20_000).map(|_| rng.random_range(0..4)).collect();
    let full = viterbi(&hmm, &obs);
    assert_eq!(full.0.len(), obs.len());
    for seg in [1, 97, 141, 20_000] {
        let c = viterbi_checkpointed_with(&hmm, &obs, seg);
        assert_eq!((&c.0, c.1.to_bits()), (&full.0, full.1.to_bits()));
    }
    check(&case, &obs[..3000]);
}
