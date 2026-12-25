"""Packet grouping within contiguous sequences, never across environments/episodes."""
import torch


def packet_groups(observation, valid, reset=None):
    """Return representative flat indices and the representative index per sample.

    Packet IDs are only unique within an episode. A sequence may start halfway
    through a held packet, so its first valid sample is always a representative.
    Padding contributes neither a representative nor a loss.
    """
    packet = observation["actor_scan_id"].squeeze(-1)
    ready = observation["actor_scan_ready"].bool().squeeze(-1)
    init = observation["actor_is_init"].bool().squeeze(-1)
    if packet.shape != valid.shape or valid.ndim != 2:
        raise ValueError("Packet grouping expects [sequence,time] metadata.")
    boundary = torch.ones_like(valid)
    boundary[:, 1:] = ((packet[:, 1:] != packet[:, :-1])
                       | (ready[:, 1:] != ready[:, :-1])
                       | init[:, 1:] | ~valid[:, :-1])
    if reset is not None:
        boundary |= reset.reshape_as(valid).bool()
    starts = (boundary & valid).reshape(-1)
    representatives = starts.nonzero(as_tuple=True)[0]
    inverse = (starts.long().cumsum(0) - 1).clamp_min(0)
    return representatives, inverse
