from hypothesis import given
from hypothesis import strategies as st

from poker_engine.pots import build_side_pots, odd_chip_order_from_button, split_amount


def test_build_side_pots_example_three_levels():
    contrib = {0: 100, 1: 50, 2: 200, 3: 0}
    pots = build_side_pots(contrib, eligible_seats=[0, 1, 2])
    assert [(p.amount, p.eligible) for p in pots] == [
        (150, (0, 1, 2)),  # main pot
        (100, (0, 2)),  # side pot 1
        (100, (2,)),  # side pot 2
    ]
    assert sum(p.amount for p in pots) == sum(contrib.values())


def test_split_amount_remainder_goes_by_order():
    # 10 chips split among 3 winners => 3 each + 1 odd chip
    out = split_amount(10, winners=[1, 3, 5], odd_chip_order=[5, 1, 3, 0, 2, 4])
    assert out[5] == 4
    assert out[1] == 3
    assert out[3] == 3


def test_odd_chip_order_rotation():
    order = odd_chip_order_from_button(button_seat=2, seats_in_table_order=[0, 1, 2, 3, 4, 5])
    assert order == [3, 4, 5, 0, 1, 2]


@given(
    contribs=st.lists(st.integers(min_value=0, max_value=5000), min_size=2, max_size=9),
    eligible_mask=st.lists(st.booleans(), min_size=2, max_size=9),
)
def test_side_pots_sum_to_total_contrib(contribs, eligible_mask):
    # Normalize lengths to match.
    n = min(len(contribs), len(eligible_mask))
    contribs = contribs[:n]
    eligible_mask = eligible_mask[:n]

    contrib = {i: contribs[i] for i in range(n)}
    eligible = [i for i in range(n) if eligible_mask[i]]
    pots = build_side_pots(contrib, eligible_seats=eligible)
    assert sum(p.amount for p in pots) == sum(contrib.values())

