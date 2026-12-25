"""IRS-accurate tax-lot accounting: calendar-day ST/LT (>365d), HIFO/FIFO, & +-30d wash-sale engine.

Enforces substantially-identical ETF groups (e.g., VOO/SPY/IVV/SPLG) so selling one at a loss
and buying a sibling within +-30 calendar days properly disallows the loss, adds it to replacement
cost basis, and tacks the original holding period!
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fll.config import WASH_SALE_GROUPS, TaxConfig


@dataclass
class TaxLot:
    ticker: str
    group: str
    shares: float
    cost_basis_per_share: float
    acquired_date: date
    disallowed_loss_added: float = 0.0


@dataclass
class SaleRecord:
    ticker: str
    sale_date: date
    shares: float
    proceeds_per_share: float
    cost_basis_per_share: float
    realized_gain_raw: float
    disallowed_wash_loss: float
    taxable_gain: float
    holding_calendar_days: int
    is_long_term: bool
    tax_owed: float


class TaxLotLedger:
    """Exact calendar-day IRS tax-lot ledger supporting HIFO/FIFO and cross-ticker wash-sales."""

    def __init__(self, config: TaxConfig | None = None, wash_groups: dict[str, str] | None = None) -> None:
        self.cfg = config or TaxConfig()
        self.groups = wash_groups if wash_groups is not None else WASH_SALE_GROUPS
        self.lots: list[TaxLot] = []
        self.sales: list[SaleRecord] = []
        self.total_tax_paid: float = 0.0
        self.total_disallowed_wash_loss: float = 0.0
        self.total_st_gains: float = 0.0
        self.total_lt_gains: float = 0.0
        self.loss_carryforward_st: float = 0.0
        self.loss_carryforward_lt: float = 0.0
        # Track recent purchases/sales in 30-day window for backward & forward wash-sale adjustments
        self._recent_loss_sales: list[tuple[SaleRecord, str, date, float]] = []

    def _group(self, ticker: str) -> str:
        return self.groups.get(ticker, ticker)

    def buy(self, ticker: str, buy_date: date, shares: float, price: float) -> TaxLot:
        if shares <= 1e-12:
            raise ValueError("shares must be positive")
        grp = self._group(ticker)
        lot = TaxLot(ticker=ticker, group=grp, shares=float(shares), cost_basis_per_share=float(price), acquired_date=buy_date)
        self.lots.append(lot)

        # Forward-window wash-sale check: did we realize a loss in the SAME group in the prior 30 calendar days?
        still_open = []
        remaining_rep_shares = lot.shares
        for rec, loss_grp, orig_acq, open_loss_shares in self._recent_loss_sales:
            day_gap = (buy_date - rec.sale_date).days
            if 0 <= day_gap <= self.cfg.wash_window_days and loss_grp == grp and open_loss_shares > 1e-12 and remaining_rep_shares > 1e-12:
                matched = min(remaining_rep_shares, open_loss_shares)
                loss_per_share = abs(rec.taxable_gain) / max(rec.shares, 1e-12)
                disallow = matched * loss_per_share
                rec.disallowed_wash_loss += disallow
                rec.taxable_gain += disallow  # Reduces negative gain toward 0
                self.total_disallowed_wash_loss += disallow
                # Add disallowed loss to replacement lot basis (and tack holding period if whole lot matched)
                lot.cost_basis_per_share += disallow / lot.shares
                lot.disallowed_loss_added += disallow
                if matched >= 0.999 * lot.shares:
                    lot.acquired_date = min(lot.acquired_date, orig_acq)
                remaining_rep_shares -= matched
                open_loss_shares -= matched
            if open_loss_shares > 1e-12 and (buy_date - rec.sale_date).days <= self.cfg.wash_window_days:
                still_open.append((rec, loss_grp, orig_acq, open_loss_shares))
        self._recent_loss_sales = still_open
        return lot

    def _find_backward_wash_replacement(self, grp: str, sale_date: date, exclude_lot: TaxLot | None = None) -> list[TaxLot]:
        """Replacement lots bought within [sale_date - 30d, sale_date] in the same substantially-identical group."""
        cands = []
        for lt in self.lots:
            if lt is exclude_lot or lt.shares <= 1e-12:
                continue
            gap = (sale_date - lt.acquired_date).days
            if lt.group == grp and 0 <= gap <= self.cfg.wash_window_days:
                cands.append(lt)
        return sorted(cands, key=lambda x: x.acquired_date)

    def sell(self, ticker: str, sale_date: date, shares: float, price: float, method: str | None = None) -> list[SaleRecord]:
        if shares <= 1e-12:
            return []
        use_method = (method or self.cfg.lot_method).upper()
        avail = [lt for lt in self.lots if lt.ticker == ticker and lt.shares > 1e-12]
        if use_method == "HIFO":
            # Highest cost basis first (tie-break: long-term before short-term, then oldest)
            avail.sort(
                key=lambda lt: (
                    -lt.cost_basis_per_share,
                    0 if (sale_date - lt.acquired_date).days >= self.cfg.lt_calendar_days else 1,
                    lt.acquired_date,
                )
            )
        else:
            avail.sort(key=lambda lt: lt.acquired_date)

        rem = float(shares)
        records: list[SaleRecord] = []
        for lt in avail:
            if rem <= 1e-12:
                break
            take = min(rem, lt.shares)
            raw_gain = take * (float(price) - lt.cost_basis_per_share)
            hold_days = (sale_date - lt.acquired_date).days
            is_lt = hold_days >= self.cfg.lt_calendar_days  # >= 366 calendar days <=> > 365 days!
            orig_acq = lt.acquired_date
            lt.shares -= take
            rem -= take

            disallowed = 0.0
            taxable = raw_gain
            if raw_gain < 0.0:
                loss_ps = abs(raw_gain) / take
                open_wash = take
                for rep in self._find_backward_wash_replacement(lt.group, sale_date, exclude_lot=lt):
                    if open_wash <= 1e-12:
                        break
                    matched = min(open_wash, rep.shares)
                    d_amt = matched * loss_ps
                    disallowed += d_amt
                    taxable += d_amt
                    rep.cost_basis_per_share += d_amt / rep.shares
                    rep.disallowed_loss_added += d_amt
                    rep.acquired_date = min(rep.acquired_date, orig_acq)
                    open_wash -= matched
                self.total_disallowed_wash_loss += disallowed
                rec = SaleRecord(
                    ticker=ticker,
                    sale_date=sale_date,
                    shares=take,
                    proceeds_per_share=float(price),
                    cost_basis_per_share=lt.cost_basis_per_share,
                    realized_gain_raw=raw_gain,
                    disallowed_wash_loss=disallowed,
                    taxable_gain=taxable,
                    holding_calendar_days=hold_days,
                    is_long_term=is_lt,
                    tax_owed=0.0,
                )
                if open_wash > 1e-12:
                    self._recent_loss_sales.append((rec, lt.group, orig_acq, open_wash))
            else:
                rec = SaleRecord(
                    ticker=ticker,
                    sale_date=sale_date,
                    shares=take,
                    proceeds_per_share=float(price),
                    cost_basis_per_share=lt.cost_basis_per_share,
                    realized_gain_raw=raw_gain,
                    disallowed_wash_loss=0.0,
                    taxable_gain=taxable,
                    holding_calendar_days=hold_days,
                    is_long_term=is_lt,
                    tax_owed=0.0,
                )
            self.sales.append(rec)
            records.append(rec)

        self.lots = [lt for lt in self.lots if lt.shares > 1e-12]
        return records

    def settle_year_tax(self, sale_year: int) -> float:
        """Net realized ST & LT gains/losses with carryforwards (annual $0 ordinary cap simplification for equity lab)."""
        yr_sales = [s for s in self.sales if s.sale_date.year == sale_year]
        st = sum(s.taxable_gain for s in yr_sales if not s.is_long_term) - self.loss_carryforward_st
        lt = sum(s.taxable_gain for s in yr_sales if s.is_long_term) - self.loss_carryforward_lt
        self.loss_carryforward_st = 0.0
        self.loss_carryforward_lt = 0.0

        # IRS cross-bucket netting
        if st < 0 and lt > 0:
            offset = min(abs(st), lt)
            st += offset
            lt -= offset
        elif lt < 0 and st > 0:
            offset = min(abs(lt), st)
            lt += offset
            st -= offset

        tax = 0.0
        if st > 0:
            tax += st * self.cfg.st_rate
            self.total_st_gains += st
        elif st < 0:
            self.loss_carryforward_st = abs(st)
        if lt > 0:
            tax += lt * self.cfg.lt_rate
            self.total_lt_gains += lt
        elif lt < 0:
            self.loss_carryforward_lt = abs(lt)

        self.total_tax_paid += tax
        return float(tax)

    def positions(self) -> dict[str, float]:
        pos: dict[str, float] = {}
        for lt in self.lots:
            pos[lt.ticker] = pos.get(lt.ticker, 0.0) + lt.shares
        return pos

    def unrealized_gain(self, prices: dict[str, float]) -> float:
        return float(sum(lt.shares * (prices[lt.ticker] - lt.cost_basis_per_share) for lt in self.lots))
