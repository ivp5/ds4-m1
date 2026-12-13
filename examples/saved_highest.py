"""Each event gives the booking, a unique revision, a start time and whether it is active."""


class Schedule:
    def board(self, events):
        """Return active bookings as sorted (time, booking) pairs."""
        latest = {}
        for booking, revision, start, active in events:
            if booking not in latest or revision > latest[booking][0]:
                latest[booking] = (revision, start, active)
        return sorted(
            (start, booking)
            for booking, (_, start, active) in latest.items()
            if active
        )
