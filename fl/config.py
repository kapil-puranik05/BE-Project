"""Settings for one federated run."""

from dataclasses import asdict, dataclass, field


def client_ids(count):
    return [f"client-{i}" for i in range(1, count + 1)]


@dataclass(frozen=True)
class Fault:
    """A fault injected on purpose. It is the ground truth for later evaluation.

    slow        training takes `factor` times as long
    network     sending the update takes `factor` times as long
    disconnect  the client trains, then fails before its update arrives
    """
    client_id: str
    rounds: tuple[int, ...]
    kind: str
    factor: float = 3.0

    def __post_init__(self):
        if self.kind not in ("slow", "network", "disconnect"):
            raise ValueError(f"unknown fault kind: {self.kind}")
        if self.factor < 1:
            raise ValueError("fault factor must be 1 or more")


@dataclass(frozen=True)
class RunConfig:
    experiment_id: str
    dataset: str = "CIFAR-100"       # or "synthetic", which needs no download
    num_clients: int = 5
    num_rounds: int = 10
    clients_per_round: int = 4
    partition: str = "dirichlet"     # or "iid"
    alpha: float = 0.5               # lower means less similar clients
    train_samples: int | None = None  # None uses the whole training set
    local_epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 0.02
    link_mb_s: float = 10.0          # simulated upload speed of a healthy client
    round_timeout_s: float = 600.0
    seed: int = 42
    faults: tuple[Fault, ...] = field(default=())

    def __post_init__(self):
        if self.dataset not in ("CIFAR-100", "synthetic"):
            raise ValueError(f"unknown dataset: {self.dataset}")
        if self.partition not in ("iid", "dirichlet"):
            raise ValueError(f"unknown partition: {self.partition}")
        if not 1 <= self.clients_per_round <= self.num_clients:
            raise ValueError("clients_per_round must be between 1 and num_clients")
        seen = set()
        for fault in self.faults:
            if fault.client_id not in client_ids(self.num_clients):
                raise ValueError(f"fault names an unknown client: {fault.client_id}")
            for round_num in fault.rounds:
                if (fault.client_id, round_num) in seen:
                    raise ValueError(f"{fault.client_id} has two faults in round {round_num}")
                seen.add((fault.client_id, round_num))

    def fault_for(self, client_id, round_num):
        for fault in self.faults:
            if fault.client_id == client_id and round_num in fault.rounds:
                return fault
        return None

    def to_dict(self):
        return asdict(self)
