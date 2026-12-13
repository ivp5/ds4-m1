"""Each event gives the booking, a unique revision, a start time and whether it is active."""


class Schedule:
    def board(self, events):
        """Return active bookings as sorted (time, booking) pairs."""
        lowest = {}
        for booking, revision, start, active in events:
            current = lowest.get(booking)
            if current is None or revision < current[0]:
                lowest[booking] = (revision, start, active)
        return sorted(
            (start, booking)
            for booking, (_, start, active) in lowest.items()
            if active
        )
