"""Inspect any proposed code before running this example. This command executes the supplied Python file."""
import argparse
import itertools
import runpy
import sys

def histories():
    slots = (('b', 3), ('b', 65), ('a', 6), ('a', 9), ('c', 0))
    # Each revision can be absent, cancelled or active, at either time.
    states = [None, (0, False), (7, False), (0, True), (7, True)]
    for assignment in itertools.product(states, repeat=len(slots)):
        events = [slot + attrs for slot, attrs in zip(slots, assignment) if attrs is not None]
        for arrival in itertools.permutations(events):
            yield arrival

def answer(events):
    # State the membership condition directly. Sorting the input would hide ties.
    return sorted((start, key) for key, rev, start, active in events
                  if active and not any(k == key and r > rev for k, r, _, _ in events))

def check(schedule, *, lowest=False):
    total = bad = 0
    for case in histories():
        expected = answer([(key, -rev, time, active) for key, rev, time, active in case]) if lowest else answer(case)
        observed = schedule().board(list(case))
        total += 1
        if observed != expected:
            if not bad:
                print(f'First mismatch for {case!r}. Expected {expected!r}, received {observed!r}.')
            bad += 1
    print(f'{total-bad}/{total} event histories passed.')
    return int(bad > 0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', help='one reviewed Python file containing Schedule')
    parser.add_argument('--lowest', action='store_true', help='lowest revision controls each booking')
    args = parser.parse_args()
    sys.exit(check(runpy.run_path(args.file)['Schedule'], lowest=args.lowest))
