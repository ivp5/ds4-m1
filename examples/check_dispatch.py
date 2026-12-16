#!/usr/bin/env python3
"""Runs the supplied Python program. Use an isolated test workspace."""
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

def examples(schedule, lowest):
    # Small public examples, independent of the reference implementation.
    a = ('room', 10, 9, True)
    b = ('room', 12, 7, True)
    c = ('room', 11, 9, False)
    cases = [
        ([b, a], [(9 if lowest else 7, 'room')]),
        ([a, c], [(9, 'room')] if lowest else []),
        ([c, b], [] if lowest else [(7, 'room')]),
        ([a, ('desk', 7, 9, True), ('hall', 0, 4, True)],
         [(4, 'hall'), (9, 'desk'), (9, 'room')]),
    ]
    for events, expected in cases:
        observed = schedule().board(events.copy())
        if observed != expected:
            rule = 'lowest' if lowest else 'highest'
            print(f'Only the {rule} revision per booking counts. For {events!r}, expected {expected!r}, got {observed!r}.')
            return 1
    print('Four examples passed. Run the full check on the proposed file.')
    return 0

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
    parser.add_argument('file', nargs='?', help='full check on this file, or four examples on ./dispatch.py if omitted')
    parser.add_argument('--lowest', action='store_true', help='lowest revision controls each booking')
    args = parser.parse_args()
    schedule = runpy.run_path(args.file or 'dispatch.py')['Schedule']
    sys.exit((check if args.file else examples)(schedule, lowest=args.lowest))
