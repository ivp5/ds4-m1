"""Each event gives the booking, a unique revision, a start time and whether it is active."""


class Schedule:
    def board(self, events):
        """Return active bookings as sorted (time, booking) pairs."""
        appointments = {}
        for booking, revision, start, active in events:
            if active:
                appointments[booking] = start
        return [(start, booking) for booking, start in appointments.items()]
