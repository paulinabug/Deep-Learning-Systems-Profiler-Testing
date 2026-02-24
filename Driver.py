import time
import psutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt

# Optional GPU util (NVIDIA only)
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False


# -------------------------
# 0) Monitoring helpers
# -------------------------
def bytes_to_mib(x: int) -> float:
    return x / (1024 ** 2)

def get_gpu_util_percent(device_index: int = 0):
    if not _NVML_OK:
        return None
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        return float(util.gpu)
    except Exception:
        return None

class LiveMonitor:
    """
    Live plots for:
      - CPU RAM (process RSS)
      - GPU memory allocated/reserved (PyTorch)
      - GPU utilization % (NVML, NVIDIA only; optional)
    """
    def __init__(self, enabled=True, device="cpu", device_index=0, refresh_every=20, window=300):
        self.enabled = enabled
        self.device = device
        self.device_index = device_index
        self.refresh_every = refresh_every
        self.window = window

        self.proc = psutil.Process()

        self.t = []
        self.cpu_rss_mib = []
        self.gpu_alloc_mib = []
        self.gpu_reserved_mib = []
        self.gpu_util = []

        if self.enabled:
            plt.ion()
            self.fig, self.ax = plt.subplots()
            self.fig.suptitle("Live Training Monitor (CPU/GPU Memory + GPU Util)")

            (self.l_cpu,) = self.ax.plot([], [], label="CPU RSS (MiB)")
            (self.l_ga,)  = self.ax.plot([], [], label="GPU allocated (MiB)")
            (self.l_gr,)  = self.ax.plot([], [], label="GPU reserved (MiB)")
            (self.l_gu,)  = self.ax.plot([], [], label="GPU util (%)")

            self.ax.set_xlabel("time (s)")
            self.ax.legend(loc="upper left")

            self.start_time = time.time()

    def _sample(self):
        now = time.time() - self.start_time

        cpu_rss = bytes_to_mib(self.proc.memory_info().rss)

        ga = gr = 0.0
        gu = None

        if self.device == "cuda" and torch.cuda.is_available():
            ga = bytes_to_mib(torch.cuda.memory_allocated(self.device_index))
            gr = bytes_to_mib(torch.cuda.memory_reserved(self.device_index))
            gu = get_gpu_util_percent(self.device_index)

        self.t.append(now)
        self.cpu_rss_mib.append(cpu_rss)
        self.gpu_alloc_mib.append(ga)
        self.gpu_reserved_mib.append(gr)
        self.gpu_util.append(float(gu) if gu is not None else float("nan"))

        # keep last `window` samples
        if len(self.t) > self.window:
            for arr in (self.t, self.cpu_rss_mib, self.gpu_alloc_mib, self.gpu_reserved_mib, self.gpu_util):
                del arr[0]

    def maybe_update(self, step: int):
        if not self.enabled:
            return
        if step % self.refresh_every != 0:
            return

        self._sample()

        self.l_cpu.set_data(self.t, self.cpu_rss_mib)
        self.l_ga.set_data(self.t, self.gpu_alloc_mib)
        self.l_gr.set_data(self.t, self.gpu_reserved_mib)
        self.l_gu.set_data(self.t, self.gpu_util)

        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


# -------------------------
# 1) Data
# -------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

# -------------------------
# 2) Model (CNN)
# -------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # (N,1,28,28) -> (N,32,28,28)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (N,32,14,14)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> (N,64,14,14)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (N,64,7,7)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # -> (N, 64*7*7)
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)

# -------------------------
# 3) Loss + Optimizer
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

# -------------------------
# 4) Train / Eval loops (with live monitor)
# -------------------------
monitor = LiveMonitor(
    enabled=True,
    device=device,
    device_index=0,     # change if you want GPU 1,2,...
    refresh_every=20,   # update plot every N training steps
    window=400          # keep last N samples on screen
)

def train_one_epoch():
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for step, (x, y) in enumerate(train_loader, start=1):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

        monitor.maybe_update(step)

    return total_loss / total, correct / total

@torch.no_grad()
def evaluate():
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total

# -------------------------
# 5) Run training
# -------------------------
epochs = 5
for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch()
    te_loss, te_acc = evaluate()
    print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | test loss {te_loss:.4f} acc {te_acc:.4f}")

# Keep plot open at end (so it doesn't instantly close)
plt.ioff()
plt.show()

# -------------------------
# 6) Save / Load
# -------------------------
torch.save(model.state_dict(), "cnn_mnist.pt")
# Load later:
# model = CNN().to(device)
# model.load_state_dict(torch.load("cnn_mnist.pt", map_location=device))
# model.eval()