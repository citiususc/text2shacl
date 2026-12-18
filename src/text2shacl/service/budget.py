"""Atomic global daily admission, conservative unknown-usage settlement and crash reconciliation.

This ledger implements the existing physical-attempt limiter protocol. Providers
chain it before their own rate limiter; it must not be pre-chained by the service.
Amounts are estimates, not a mathematical bound on provider billing.
"""
from dataclasses import dataclass
from datetime import datetime, time as datetime_time, timedelta, timezone
import math
import time
import uuid
from zoneinfo import ZoneInfo

from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.inference.rate_limit import ChainedLimiter as ChainedLimiter  # approved compatibility alias
from .errors import ServiceError
from .settings import UNITS

__all__ = ['DailyBudgetLimiter', 'BudgetInsufficient', 'BudgetTicket', 'ChainedLimiter']


class BudgetInsufficient(BaseException):
    """An attempt cannot fit even in a fresh day; worker must mark operational FAILED."""
    code = 'BUDGET_INSUFFICIENT'


@dataclass
class BudgetTicket:
    entry_id: str | None
    settled: bool = False


class DailyBudgetLimiter:
    def __init__(self, db, settings, clock=time.time, *, before_attempt=None):
        self.db, self.settings, self.clock = db, settings, clock
        self.zone = ZoneInfo(settings.timezone)
        self.reset = datetime_time.fromisoformat(settings.reset_time)
        self.before_attempt = before_attempt

    def period(self):
        now = datetime.fromtimestamp(self.clock(), timezone.utc)
        date = now.astimezone(self.zone).date()

        def boundary(day):
            # fold=0: first occurrence in autumn. A nonexistent spring time is
            # normalized forward by its UTC round-trip. No restart resets a day.
            return datetime.combine(day, self.reset, self.zone).replace(fold=0).astimezone(timezone.utc)

        start = boundary(date)
        if start > now:
            date -= timedelta(days=1)
            start = boundary(date)
        end = boundary(date + timedelta(days=1))
        return start.isoformat(), max(1, math.ceil((end - now).total_seconds()))

    def _need(self, reservation):
        if isinstance(reservation, dict):
            if set(reservation) - set(UNITS):
                raise ValueError('Unknown budget unit.')
            need = {unit: reservation.get(unit, 1 if unit == 'physical_attempts' else 0) for unit in UNITS}
        elif getattr(reservation, 'kind', 'chat') == 'embedding':  # An embedding request
            need = dict(chat_input_tokens=0, chat_output_tokens=0, embedding_tokens=reservation.input_tokens,
                        physical_attempts=1)
        else:
            need = dict(chat_input_tokens=reservation.input_tokens, chat_output_tokens=reservation.output_tokens,
                        embedding_tokens=0, physical_attempts=1)
        if any(type(value) is not int or value < 0 for value in need.values()) or need['physical_attempts'] != 1:
            raise ValueError('An attempt requires nonnegative integer token estimates and one physical attempt.')
        return need

    @staticmethod
    def _totals(connection, day):
        row = connection.execute('SELECT ' + ','.join('coalesce(sum(' + unit + '),0)' for unit in UNITS) +
                                 " FROM budget_entries WHERE day=? AND state IN ('reserved','consumed','reconciled')", (day,)).fetchone()
        return dict(zip(UNITS, row))

    def acquire(self, reservation, *, remaining=None, telemetry=None):
        if self.before_attempt is not None:
            self.before_attempt()
        need = self._need(reservation)
        if not self.settings.enabled:
            return BudgetTicket(None)
        if any(need[unit] > getattr(self.settings, unit) for unit in UNITS):
            raise BudgetInsufficient('A physical attempt exceeds a total daily quota.')
        with self.db.transaction() as connection:
            day, _ = self.period()
            total = self._totals(connection, day)
            if any(total[unit] + need[unit] > getattr(self.settings, unit) for unit in UNITS):
                raise RunInterrupted('budget')
            identifier = uuid.uuid4().hex
            connection.execute('''INSERT INTO budget_entries VALUES(?,?,?,'reserved',?,?,?,?)''',
                               (identifier, day, self.clock(), *(need[unit] for unit in UNITS)))
        return BudgetTicket(identifier)

    def settle(self, ticket, *, succeeded=False, usage=None, telemetry=None, **_):
        if ticket.entry_id is None:
            ticket.settled = True
            return
        with self.db.transaction() as connection:
            row = connection.execute("SELECT * FROM budget_entries WHERE id=? AND state IN ('reserved','reconciled')",
                                     (ticket.entry_id,)).fetchone()
            if row is not None:
                amounts = {unit: row[unit] for unit in UNITS}
                # Partial or unknown usage never zeroes an unknown reservation.
                aliases = {'chat_input_tokens': ('chat_input_tokens', 'prompt_tokens', 'input_tokens'),
                           'chat_output_tokens': ('chat_output_tokens', 'completion_tokens', 'output_tokens'),
                           'embedding_tokens': ('embedding_tokens',)}
                if succeeded and isinstance(usage, dict):
                    for unit, names in aliases.items():
                        value = next((usage[key] for key in names if key in usage), None)
                        if type(value) is int and value >= 0:
                            amounts[unit] = max(amounts[unit], value) if row['state'] == 'reconciled' else value
                connection.execute('''UPDATE budget_entries SET state='consumed',chat_input_tokens=?,
                    chat_output_tokens=?,embedding_tokens=?,physical_attempts=? WHERE id=? AND state IN ('reserved','reconciled') ''',
                                   (*(amounts[unit] for unit in UNITS), ticket.entry_id))
        ticket.settled = True

    def release(self, ticket, **_):
        """Only for admission that never reached a physical attempt (policy deadline)."""
        if ticket.entry_id is not None:
            with self.db.transaction() as connection:
                connection.execute("DELETE FROM budget_entries WHERE id=? AND state IN ('reserved','reconciled')",
                                   (ticket.entry_id,))
        ticket.settled = True

    def reconcile(self, *, restart=False):
        with self.db.transaction() as connection:
            where, parameters = ('', ()) if restart else (' AND created<=?',
                (self.clock() - self.settings.reservation_ttl_seconds,))
            cursor = connection.execute("UPDATE budget_entries SET state='reconciled' WHERE state='reserved'" + where,
                                        parameters)
            return cursor.rowcount

    def totals(self):
        with self.db.read() as connection:
            return self._totals(connection, self.period()[0])

    def admit_translation(self):
        if self.settings.enabled:
            totals = self.totals()
            if any(totals[unit] >= getattr(self.settings, unit) for unit in UNITS):
                after = self.period()[1]
                raise ServiceError('DAILY_BUDGET_EXCEEDED', 'Daily service budget exhausted.', 429, retryable=True,
                                   retry_after=after, details={'retry_after_seconds': after})


