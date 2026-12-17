"""Daily physical-attempt accounting through the real policy protocol with fake attempts."""
from tests.support.api.support import Checks, Clock, scratch
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy, ProviderError, call_with_policy
from text2shacl.inference.rate_limit import Reservation, ChainedLimiter as ProviderChain
from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.service.budget import DailyBudgetLimiter, BudgetInsufficient, ChainedLimiter
from text2shacl.service.db import Database
from text2shacl.service.errors import ServiceError
from text2shacl.service.settings import Budget


def main():
    c, clock = Checks(), Clock()
    c.check(ChainedLimiter is ProviderChain, 'service compatibility name is the provider chain, with no second implementation')
    with scratch() as directory:
        db = Database(directory)
        config = Budget(enabled=True, chat_input_tokens=10, chat_output_tokens=10, embedding_tokens=10,
                        physical_attempts=10, reservation_ttl_seconds=10.0)
        ledger = DailyBudgetLimiter(db, config, clock)
        def attempt(_):
            try:
                return ledger.acquire(Reservation(10, 10))
            except RunInterrupted:
                return None
        with ThreadPoolExecutor(12) as pool:
            tickets = [ticket for ticket in pool.map(attempt, range(12)) if ticket]
        c.check(len(tickets) == 1, 'concurrent last balance admits exactly one physical attempt')
        c.raises(ServiceError, ledger.admit_translation, 'exhaustion rejects new translation', 'DAILY_BUDGET_EXCEEDED')
        ledger.settle(tickets[0], succeeded=True, usage=None)
        c.check(ledger.totals()['chat_output_tokens'] == 10, 'unknown usage consumes reservation, never zero')
        ledger.settle(tickets[0], succeeded=True, usage={'completion_tokens': 0})
        c.check(ledger.totals()['chat_output_tokens'] == 10, 'settlement is idempotent')
        c.raises(BudgetInsufficient, lambda: ledger.acquire(Reservation(11, 0)), 'operation above total never enters daily pause loop')
        clock.advance(86400)
        c.check(ledger.totals()['chat_input_tokens'] == 0, 'real day boundary resets availability')
        ticket = ledger.acquire(Reservation(7, 6))
        ledger.settle(ticket, succeeded=True, usage={'prompt_tokens': 2, 'completion_tokens': 3})
        c.check(ledger.totals()['chat_input_tokens'] == 2 and ledger.totals()['chat_output_tokens'] == 3,
                'reported input and output settle independently')
        ticket = ledger.acquire({'embedding_tokens': 7})
        ledger.settle(ticket, succeeded=True, usage={'embedding_tokens': 4})
        c.check(ledger.totals()['embedding_tokens'] == 4, 'embedding units remain separate from chat')
        ticket = ledger.acquire(Reservation(2, 1))
        restart = DailyBudgetLimiter(Database(directory), config, clock)
        c.check(restart.reconcile(restart=True) == 1, 'restart consumes uncertain in-flight reservation')
        c.check(restart.totals() == ledger.totals(), 'restart cannot reset budget')
        ledger.settle(ticket, succeeded=True, usage={'completion_tokens': 0})
        c.check(ledger.totals()['chat_output_tokens'] == 5, 'late settlement cannot erase reconciled consumption')
        ticket = ledger.acquire(Reservation(1, 1))
        c.check(ledger.reconcile() == 0, 'fresh reservation not prematurely consumed')
        clock.advance(11)
        c.check(ledger.reconcile() == 1, 'stale reservation reconciled periodically')
        ledger.settle(ticket, succeeded=True, usage={'prompt_tokens': 2, 'completion_tokens': 2})
        c.check(ledger.totals()['chat_input_tokens'] == 5 and ledger.totals()['chat_output_tokens'] == 7,
                'late reported usage above a reconciled estimate is still charged')
        before_release = ledger.totals()
        ticket = ledger.acquire(Reservation(1, 1))
        ledger.release(ticket)
        c.check(ledger.totals() == before_release, 'deadline before physical send releases reservation')
        clock.advance(86400)
        calls = []
        def provider(deadline):
            calls.append(1)
            if len(calls) == 1:
                raise ProviderError('synthetic unavailable', transient=True, status=503)
            return {'input_tokens': 1, 'output_tokens': 1}
        retry = RetryPolicy(max_retries=1, initial_delay_seconds=0.0, jitter_fraction=0.0, coordinate_cooldown=False)
        call_with_policy(provider, retry, TimeoutPolicy(), is_transient=lambda exc: isinstance(exc, ProviderError),
                         limiter=ledger, reservation=Reservation(2, 2), usage_of=lambda result: result, sleep=lambda _: None)
        total = ledger.totals()
        c.check(len(calls) == 2 and total['physical_attempts'] == 2, 'real policy reserves every physical retry')
        c.check(total['chat_input_tokens'] == 3 and total['chat_output_tokens'] == 3, 'failed attempt conservatively consumed plus successful reported usage')
        def paused(deadline):
            raise RunInterrupted('cancel')
        c.raises(RunInterrupted, lambda: call_with_policy(paused, retry, TimeoutPolicy(), is_transient=lambda _: False,
            limiter=ledger, reservation=Reservation(1, 1)), 'BaseException preserves physical attempt consumption')
        c.check(ledger.totals()['physical_attempts'] == 3, 'interrupted physical attempt accounted once')
        class RefusingRate:
            def acquire(self, *args, **kwargs):
                raise RuntimeError('synthetic rate refusal')
        before = ledger.totals()
        chain = ChainedLimiter(ledger, RefusingRate())
        c.raises(RuntimeError, lambda: chain.acquire(Reservation(1, 1), remaining=lambda: 10.0), 'rate refusal releases unused budget reservation')
        c.check(before == ledger.totals(), 'chained admission failure never consumes a physical attempt')
        class DelayedRefusingRate:
            def acquire(self, *args, **kwargs):
                clock.advance(11)
                ledger.reconcile()
                raise RuntimeError('synthetic rate wait expired before physical send')
        c.raises(RuntimeError, lambda: ChainedLimiter(ledger, DelayedRefusingRate()).acquire(Reservation(1, 1), remaining=lambda: 10.0),
                 'rate wait can outlive budget reservation TTL without sending an attempt')
        c.check(before == ledger.totals(), 'proven unsent admission releases even a reconciled reservation')
        c.raises(ValueError, lambda: ledger.acquire({'chat_input_tokens': True}), 'boolean estimates refused')
        c.raises(ValueError, lambda: ledger.acquire({'embedding_tokens': -1}), 'negative estimates refused')
        # Reset is an absolute instant even across DST; first fold, spring gap forward.
        dst = DailyBudgetLimiter(db, config.model_copy(update={'timezone': 'Europe/Madrid', 'reset_time': '02:30'}), clock)
        clock.value = datetime.fromisoformat('2026-03-29T00:30:00+00:00').timestamp()
        c.check(dst.period()[1] == 3600, 'spring nonexistent reset maps forward to real instant')
        clock.value = datetime.fromisoformat('2026-10-25T00:31:00+00:00').timestamp()
        c.check(dst.period()[0].startswith('2026-10-25T00:30'), 'autumn reset uses first fold once')
        disabled = DailyBudgetLimiter(db, Budget(), clock)
        c.check(disabled.acquire(Reservation(10000000)).entry_id is None, 'local budget off by default')
    c.finish()


if __name__ == '__main__':
    main()
