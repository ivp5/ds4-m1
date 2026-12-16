"""Replay four reviewed, saved Python answers. No weights, installer or network."""
import argparse

import dispatch
import saved_first
import saved_highest
import saved_lowest
import saved_retry
from check_dispatch import answer, histories


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def earlier(events):
    # Reversing the order of the keys turns lowest into highest.
    return answer([(key, -rev, start, active) for key, rev, start, active in events])


def appointments():
    print("1. Would a cancelled booking return?")
    events = [('b', 65, 0, False), ('b', 3, 7, True)]
    print("The cancellation (revision 65) arrives before the booking (revision 3 at 07:00).")
    latest = saved_highest.Schedule().board(events.copy())
    oldest = saved_lowest.Schedule().board(events.copy())
    original = dispatch.Schedule().board(events.copy())
    print("Broken board           ", original)
    print("Highest revision wins  ", latest)
    print("Lowest revision wins   ", oldest)
    require(latest == answer(events) == [] and oldest == earlier(events) == [(7, 'b')]
            and original == oldest, "Could not reproduce the opposing answers.")
    print("Remove either event and the two rules agree.")
    for event in events:
        require(earlier([event]) == answer([event]), "One event unexpectedly separated the rules.")


def incident():
    print("\n2. Did a retry fix a bug or trade it for another?")
    print("Report a setting only if nobody reads it. Both answers saw the tests.")
    name = 'HY4_REPORT'
    set_only = f"os.environ['{name}'] = '1'\n"
    seen = set_only + f"print(os.environ.get('{name}'))\n"
    for label, text, want in [('Set and read', seen, []), ('Set only', set_only, [name])]:
        a, b = saved_first.unread(text, set()), saved_retry.unread(text, set())
        print(f"{label:13} expected {want!s:16} first {a!s:16} retry {b!s}")
        require(a == [name] and b == [], "Could not reproduce the two conflicting repairs.")
    print("The retry fixed the reported case and lost one that had worked.")


def check_all():
    print("\nChecking both saved bookings against both rules...")
    matches = [0] * 4
    different = total = 0
    for events in histories():
        high, low = answer(events), earlier(events)
        a = saved_highest.Schedule().board(list(events))
        b = saved_lowest.Schedule().board(list(events))
        total += 1
        different += high != low
        for i, ok in enumerate((a == high, a == low, b == high, b == low)):
            matches[i] += ok
    print(f"{different:,} of {total:,} histories distinguish the rules.")
    print("Saved answer      Pass highest   Pass lowest")
    print(f"Highest           {matches[0]:12,} {matches[1]:13,}")
    print(f"Lowest            {matches[2]:12,} {matches[3]:13,}")
    require((total, different) == (157781, 127720) and matches == [total, 30061, 30061, total],
            "History audit disagrees with the saved results.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all', action='store_true', help='check both saved answers on all booking histories')
    args = p.parse_args()
    print("Saved answers only. No new inference.")
    appointments()
    incident()
    if args.all:
        check_all()
