"""Runtime compatibility for the SN498 neurons on bittensor 10.5.

bittensor 10.x decodes the current subtensor runtime natively (NetUid, stake and consensus
newtypes) and handles commit-reveal itself, so the 9.x monkeypatches that used to live here
were removed. What remains is non-interactive coldkey unlocking for supervised nodes.

The module name is kept because neurons and scripts import it for its side effect.
"""

from __future__ import annotations

import os

import bittensor as bt

_BaseWallet = bt.Wallet


class PasswordWallet(_BaseWallet):
    """Wallet that unlocks the coldkey with BITTENSOR_WALLET_PASSWORD instead of a TTY prompt."""

    @property
    def coldkey(self):
        return self.get_coldkey(password=os.getenv("BITTENSOR_WALLET_PASSWORD"))

    def unlock_coldkey(self):
        return self.get_coldkey(password=os.getenv("BITTENSOR_WALLET_PASSWORD"))


if not issubclass(bt.Wallet, PasswordWallet):
    bt.Wallet = PasswordWallet
