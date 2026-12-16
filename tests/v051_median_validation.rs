fn old_median_17(vals: &[f64; 17]) -> f64 {
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[8]
}

fn new_median_17(vals: &[f64; 17]) -> f64 {
    let mut arr = *vals;
    *arr.select_nth_unstable_by(8, f64::total_cmp).1
}

#[test]
#[allow(clippy::approx_constant)]
fn v051_median17_bit_exact_equivalence() {
    // 1. Tamamen eşit değerler
    for &x in &[
        0.0,
        -0.0,
        1.0,
        -42.5,
        1e-300,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ] {
        let arr = [x; 17];
        assert_eq!(old_median_17(&arr).to_bits(), new_median_17(&arr).to_bits());
    }

    // 2. Tekrarlanan değerler
    let repeated = [
        3.0, 1.0, 2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 2.0, 1.0, 3.0, 2.0,
    ];
    assert_eq!(
        old_median_17(&repeated).to_bits(),
        new_median_17(&repeated).to_bits()
    );

    // 3. Negatif ve pozitif değerler
    let neg_pos = [
        -100.0, 50.0, -0.5, 0.5, -12.3, 12.3, -1e-6, 1e-6, 0.0, -999.0, 999.0, -3.14, 2.71, -42.0,
        42.0, -0.001, 0.001,
    ];
    assert_eq!(
        old_median_17(&neg_pos).to_bits(),
        new_median_17(&neg_pos).to_bits()
    );

    // 4. Çok küçük ve çok büyük değerler (subnormal dahil)
    let extremes = [
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-315,
        -1e-315,
        1e305,
        -1e305,
        1e-12,
        0.0,
        1.0,
        1e-100,
        1e100,
        -1e-100,
        -1e100,
        f64::EPSILON,
        -f64::EPSILON,
    ];
    assert_eq!(
        old_median_17(&extremes).to_bits(),
        new_median_17(&extremes).to_bits()
    );

    // 5. -0.0 ve +0.0 ayrımı (9 tane -0.0, 8 tane +0.0 -> ortanca -0.0; tersi -> +0.0)
    let neg_zero_maj = [
        0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0,
        0.0,
    ];
    // 8 tane +0.0, 9 tane -0.0 -> index 8 (-0.0 < +0.0) = -0.0
    assert_eq!(
        old_median_17(&neg_zero_maj).to_bits(),
        new_median_17(&neg_zero_maj).to_bits()
    );
    assert_eq!(new_median_17(&neg_zero_maj).to_bits(), (-0.0_f64).to_bits());

    let pos_zero_maj = [
        0.0, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0,
    ];
    assert_eq!(
        old_median_17(&pos_zero_maj).to_bits(),
        new_median_17(&pos_zero_maj).to_bits()
    );
    assert_eq!(new_median_17(&pos_zero_maj).to_bits(), (0.0_f64).to_bits());

    // 6. Özel kayan nokta değerleri (-NaN, +NaN, -Inf, +Inf, -0.0, +0.0)
    let neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
    let pos_nan = f64::NAN;
    let special = [
        pos_nan,
        f64::INFINITY,
        f64::NEG_INFINITY,
        neg_nan,
        -0.0,
        0.0,
        1.0,
        -1.0,
        1e-12,
        1e12,
        -1e12,
        pos_nan,
        neg_nan,
        0.5,
        -0.5,
        f64::MIN_POSITIVE,
        f64::MAX,
    ];
    assert_eq!(
        old_median_17(&special).to_bits(),
        new_median_17(&special).to_bits()
    );

    // 7. 10.000 adet 17 elemanlı deterministik rastgele dizi
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..10_000 {
        let mut arr = [0.0_f64; 17];
        for slot in &mut arr {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (seed >> 11) as f64 / ((1u64 << 53) as f64);
            *slot = if (seed & 1) == 0 {
                bits * 100.0
            } else {
                -bits * 100.0
            };
        }
        assert_eq!(old_median_17(&arr).to_bits(), new_median_17(&arr).to_bits());
    }
}
