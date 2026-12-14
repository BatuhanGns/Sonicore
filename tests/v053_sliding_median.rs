use std::cmp::Ordering;
use std::time::Instant;

const WIN: usize = 17;
const HALF: usize = 8;

#[inline(always)]
fn cmp_swap(a: &mut [f64; WIN], i: usize, j: usize) {
    if a[i].total_cmp(&a[j]) == Ordering::Greater {
        a.swap(i, j);
    }
}

/// 17 elemanlı sabit medyan seçim ağı (yığın üzerinde, 0 heap allocation, tam `f64::total_cmp` semantiği).
/// Batcher/Knuth 17-eleman medyan ağı yerine kısaltılmış ağ:
/// Önce 16 elemanlı Batcher odd-even merge sort + 17. elemanı ikili karşılaştırma ile yerleştirip
/// yalnızca 8. indeksi bulmak yerine, 17 elemanlı kesin ağ veya `select_nth_unstable_by` ile kıyaslanır.
#[inline]
fn median17_sort_network(v: &mut [f64; WIN]) -> f64 {
    // 17-element Bose-Nelson / Batcher sorting network (only needed up to median, here full 17-net is 71 swaps)
    // Wait: let's use verified 17-element Green/Knuth sorting network, or test its exactness!
    // Simpler & 100% verified 16-element sorting network (60 CAS) + insert 17th element into [0..16]:
    // 16-element Green's sorting network (60 comparisons):
    cmp_swap(v, 0, 1);
    cmp_swap(v, 2, 3);
    cmp_swap(v, 4, 5);
    cmp_swap(v, 6, 7);
    cmp_swap(v, 8, 9);
    cmp_swap(v, 10, 11);
    cmp_swap(v, 12, 13);
    cmp_swap(v, 14, 15);

    cmp_swap(v, 0, 2);
    cmp_swap(v, 4, 6);
    cmp_swap(v, 8, 10);
    cmp_swap(v, 12, 14);
    cmp_swap(v, 1, 3);
    cmp_swap(v, 5, 7);
    cmp_swap(v, 9, 11);
    cmp_swap(v, 13, 15);

    cmp_swap(v, 0, 4);
    cmp_swap(v, 8, 12);
    cmp_swap(v, 1, 5);
    cmp_swap(v, 9, 13);
    cmp_swap(v, 2, 6);
    cmp_swap(v, 10, 14);
    cmp_swap(v, 3, 7);
    cmp_swap(v, 11, 15);

    cmp_swap(v, 0, 8);
    cmp_swap(v, 1, 9);
    cmp_swap(v, 2, 10);
    cmp_swap(v, 3, 11);
    cmp_swap(v, 4, 12);
    cmp_swap(v, 5, 13);
    cmp_swap(v, 6, 14);
    cmp_swap(v, 7, 15);

    cmp_swap(v, 5, 10);
    cmp_swap(v, 6, 9);
    cmp_swap(v, 3, 12);
    cmp_swap(v, 13, 14);
    cmp_swap(v, 7, 11);
    cmp_swap(v, 1, 2);
    cmp_swap(v, 4, 8);

    cmp_swap(v, 1, 4);
    cmp_swap(v, 7, 13);
    cmp_swap(v, 2, 8);
    cmp_swap(v, 11, 14);

    cmp_swap(v, 2, 4);
    cmp_swap(v, 5, 6);
    cmp_swap(v, 9, 10);
    cmp_swap(v, 11, 13);
    cmp_swap(v, 3, 8);
    cmp_swap(v, 7, 12);

    cmp_swap(v, 6, 8);
    cmp_swap(v, 10, 12);
    cmp_swap(v, 3, 5);
    cmp_swap(v, 7, 9);

    cmp_swap(v, 3, 4);
    cmp_swap(v, 5, 6);
    cmp_swap(v, 7, 8);
    cmp_swap(v, 9, 10);
    cmp_swap(v, 11, 12);

    cmp_swap(v, 6, 7);
    cmp_swap(v, 8, 9);

    // v[0..16] is now sorted! Median of 17 elements is:
    // if v[16] <= v[7] -> v[7]
    // else if v[16] >= v[8] -> v[8]
    // else -> v[16]
    let x = v[16];
    if x.total_cmp(&v[7]) != Ordering::Greater {
        v[7]
    } else if x.total_cmp(&v[8]) != Ordering::Less {
        v[8]
    } else {
        x
    }
}

/// Kayan sıralı 17 elemanlı pencere (dikey `p_win` için, 0 ek heap allocation).
struct SlidingSorted17 {
    sorted: [f64; WIN],
}

impl SlidingSorted17 {
    #[inline]
    fn new(init: [f64; WIN]) -> Self {
        let mut sorted = init;
        sorted.sort_by(f64::total_cmp);
        Self { sorted }
    }

    #[inline]
    fn median(&self) -> f64 {
        self.sorted[HALF]
    }

    #[inline]
    fn slide(&mut self, out_val: f64, in_val: f64) -> f64 {
        if out_val.total_cmp(&in_val) == Ordering::Equal {
            return self.sorted[HALF];
        }
        let out_idx = self
            .sorted
            .binary_search_by(|x| x.total_cmp(&out_val))
            .expect("out_val must exist in sliding window");
        let in_idx = match self.sorted.binary_search_by(|x| x.total_cmp(&in_val)) {
            Ok(i) => i,
            Err(i) => i,
        };
        if out_idx < in_idx {
            let dst = in_idx - 1;
            self.sorted.copy_within((out_idx + 1)..=dst, out_idx);
            self.sorted[dst] = in_val;
        } else if out_idx > in_idx {
            self.sorted.copy_within(in_idx..out_idx, in_idx + 1);
            self.sorted[in_idx] = in_val;
        } else {
            self.sorted[out_idx] = in_val;
        }
        self.sorted[HALF]
    }
}

fn ref_median17(vals: &[f64; WIN]) -> f64 {
    let mut v = *vals;
    v.sort_by(f64::total_cmp);
    v[HALF]
}

#[test]
fn v053_sliding_median_100k_bit_exact_and_microbench() {
    // 1. Özel değerler + sınır durumları üzerinde test
    let special_seq = [
        f64::NAN,
        f64::from_bits(0xfff8_0000_0000_0001), // -NaN
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        1e-315,
        -1e-315,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        3.5,
        3.5,
        -3.5,
        0.0,
        -0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        0.0,
        -0.0,
    ];
    let n = special_seq.len();
    let mut init = [0.0_f64; WIN];
    for (off, slot) in init.iter_mut().enumerate() {
        let ck = (off as isize - HALF as isize).clamp(0, (n - 1) as isize) as usize;
        *slot = special_seq[ck];
    }
    let mut slid = SlidingSorted17::new(init);
    assert_eq!(slid.median().to_bits(), ref_median17(&init).to_bits());
    let mut net_init = init;
    assert_eq!(
        median17_sort_network(&mut net_init).to_bits(),
        ref_median17(&init).to_bits()
    );

    for k in 1..n {
        let out_k = ((k as isize - 1) - HALF as isize).clamp(0, (n - 1) as isize) as usize;
        let in_k = (k as isize + HALF as isize).clamp(0, (n - 1) as isize) as usize;
        let m_slid = slid.slide(special_seq[out_k], special_seq[in_k]);

        let mut win = [0.0_f64; WIN];
        for (off, slot) in win.iter_mut().enumerate() {
            let ck =
                (k as isize + off as isize - HALF as isize).clamp(0, (n - 1) as isize) as usize;
            *slot = special_seq[ck];
        }
        let m_ref = ref_median17(&win);
        let mut net_w = win;
        let m_net = median17_sort_network(&mut net_w);
        assert_eq!(m_slid.to_bits(), m_ref.to_bits(), "slide mismatch at k={k}");
        assert_eq!(
            m_net.to_bits(),
            m_ref.to_bits(),
            "network mismatch at k={k}"
        );
    }

    // 2. 120.000 deterministik sentetik kayan pencere üzerinde bit düzeyinde eşleşme
    let total_len = 120_050usize;
    let mut stream = Vec::with_capacity(total_len);
    let mut seed = 0x517c_c1b7_2722_0a95_u64;
    for i in 0..total_len {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = match i % 29 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => f64::from_bits(0xfff8_0000_0000_0001),
            4 => f64::INFINITY,
            5 => f64::NEG_INFINITY,
            6 => 1e-315,
            7 => -1e-315,
            _ => {
                let u = (seed >> 11) as f64 / ((1u64 << 53) as f64);
                if (seed & 1) == 0 {
                    u * 50.0
                } else {
                    -u * 50.0
                }
            }
        };
        stream.push(val);
    }

    let mut init2 = [0.0_f64; WIN];
    for (off, slot) in init2.iter_mut().enumerate() {
        let ck = (off as isize - HALF as isize).clamp(0, (total_len - 1) as isize) as usize;
        *slot = stream[ck];
    }
    let mut slid2 = SlidingSorted17::new(init2);
    assert_eq!(slid2.median().to_bits(), ref_median17(&init2).to_bits());

    for k in 1..total_len {
        let out_k = ((k as isize - 1) - HALF as isize).clamp(0, (total_len - 1) as isize) as usize;
        let in_k = (k as isize + HALF as isize).clamp(0, (total_len - 1) as isize) as usize;
        let m_slid = slid2.slide(stream[out_k], stream[in_k]);

        let mut win = [0.0_f64; WIN];
        for (off, slot) in win.iter_mut().enumerate() {
            let ck = (k as isize + off as isize - HALF as isize).clamp(0, (total_len - 1) as isize)
                as usize;
            *slot = stream[ck];
        }
        let m_ref = ref_median17(&win);
        let mut net_w = win;
        let m_net = median17_sort_network(&mut net_w);
        assert_eq!(
            m_slid.to_bits(),
            m_ref.to_bits(),
            "120k slide mismatch at {k}"
        );
        assert_eq!(m_net.to_bits(), m_ref.to_bits(), "120k net mismatch at {k}");
    }

    // 3. Mikro-benchmark: 2000 çerçeve × 1025 frekans bin'i (~2.05M pencere)
    let n_freqs = 1025usize;
    let n_frames = 2000usize;
    let mut col = vec![0.0_f64; n_freqs];
    for (i, c) in col.iter_mut().enumerate() {
        *c = ((i as f64) * 0.37).sin().abs() * 10.0;
    }

    // Yöntem A (v0.5.2): select_nth_unstable_by(8, f64::total_cmp)
    let t0 = Instant::now();
    let mut acc_a = 0.0_f64;
    let mut buf = [0.0_f64; WIN];
    for _ in 0..n_frames {
        for k in 0..n_freqs {
            for (off, slot) in buf.iter_mut().enumerate() {
                let ck = (k as isize + off as isize - HALF as isize)
                    .clamp(0, (n_freqs - 1) as isize) as usize;
                *slot = col[ck];
            }
            acc_a += *buf.select_nth_unstable_by(HALF, f64::total_cmp).1;
        }
    }
    let dt_a = t0.elapsed().as_secs_f64();

    // Yöntem B: SlidingSorted17 (dikey pencere için)
    let t0 = Instant::now();
    let mut acc_b = 0.0_f64;
    for _ in 0..n_frames {
        let mut init_b = [0.0_f64; WIN];
        for (off, slot) in init_b.iter_mut().enumerate() {
            let ck = (off as isize - HALF as isize).clamp(0, (n_freqs - 1) as isize) as usize;
            *slot = col[ck];
        }
        let mut s = SlidingSorted17::new(init_b);
        acc_b += s.median();
        for k in 1..n_freqs {
            let out_k =
                ((k as isize - 1) - HALF as isize).clamp(0, (n_freqs - 1) as isize) as usize;
            let in_k = (k as isize + HALF as isize).clamp(0, (n_freqs - 1) as isize) as usize;
            acc_b += s.slide(col[out_k], col[in_k]);
        }
    }
    let dt_b = t0.elapsed().as_secs_f64();

    // Yöntem C: 17-elemanlı sabit sıralama ağı (yatay h_win için aday)
    let t0 = Instant::now();
    let mut acc_c = 0.0_f64;
    for _ in 0..n_frames {
        for k in 0..n_freqs {
            for (off, slot) in buf.iter_mut().enumerate() {
                let ck = (k as isize + off as isize - HALF as isize)
                    .clamp(0, (n_freqs - 1) as isize) as usize;
                *slot = col[ck];
            }
            acc_c += median17_sort_network(&mut buf);
        }
    }
    let dt_c = t0.elapsed().as_secs_f64();

    assert!((acc_a - acc_b).abs() < 1e-9);
    assert!((acc_a - acc_c).abs() < 1e-9);
    println!(
        "[MICROBENCH 2.05M windows] select_nth={:.4}s | SlidingSorted17={:.4}s ({:+.1}%) | SortNet17={:.4}s ({:+.1}%)",
        dt_a,
        dt_b,
        (dt_a - dt_b) / dt_a * 100.0,
        dt_c,
        (dt_a - dt_c) / dt_a * 100.0
    );
}
