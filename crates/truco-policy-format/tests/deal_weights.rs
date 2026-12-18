use std::collections::HashSet;
use truco_policy_format::abstraction::{enumerate_deals, TurnupClass};

#[test]
fn every_deal_matches_sampling_six_physical_cards_without_replacement() {
    // Check the actual probability of each deal. Normalizing the weights
    // would hide a missing deal or a consistent multiplicity error.
    let ordered_draws = (34_u64..=39).product::<u64>();
    for tc in TurnupClass::all() {
        let mut seen = HashSet::new();
        let mut total = 0;
        for deal in enumerate_deals(&tc) {
            let mut remaining = [4_u64; 13];
            remaining[tc.blocked_plain_level as usize] = 3;
            remaining[9..].fill(1);
            let mut ways = 1;
            let mut key = [0_u8; 6];
            for (seat, hand) in deal.hands.iter().enumerate() {
                assert_eq!(hand.len(), 3);
                let mut copies = [0_u64; 13];
                let mut permutations = 6;
                for (i, card) in hand.iter().enumerate() {
                    let index = card.type_index();
                    key[seat * 3 + i] = index as u8;
                    assert!(remaining[index] > 0);
                    ways *= remaining[index];
                    remaining[index] -= 1;
                    copies[index] += 1;
                    permutations /= copies[index];
                }
                key[seat * 3..seat * 3 + 3].sort_unstable();
                ways *= permutations;
            }
            assert!(seen.insert(key), "duplicate deal {key:?} for {tc:?}");
            assert!((deal.weight - ways as f64 / ordered_draws as f64).abs() < 1e-15);
            total += ways;
        }
        assert_eq!(total, ordered_draws, "incomplete deal space for {tc:?}");
    }
}
