import torch, torch.nn as nn, torch.nn.functional as F
try:
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool
    PYG = True
except Exception:
    PYG = False

class TinyGAT(nn.Module):
    def __init__(self, in_ch, hid, out_ch, heads1=4, heads2=2, dropout=0.4):
        super().__init__(); assert PYG, "Install torch-geometric"
        self.pre = nn.Sequential(nn.Linear(in_ch, hid), nn.ReLU(True), nn.BatchNorm1d(hid))
        self.g1 = GATConv(hid, hid, heads=heads1, dropout=dropout); self.n1 = nn.BatchNorm1d(hid*heads1)
        self.g2 = GATConv(hid*heads1, hid, heads=heads2, dropout=dropout); self.n2 = nn.BatchNorm1d(hid*heads2)
        self.out = nn.Linear(hid*heads2, out_ch); self.dropout = dropout

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        if batch is None: batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = self.pre(x)
        x = F.elu(self.g1(x, ei)); x = F.dropout(x, p=self.dropout, training=self.training); x = self.n1(x)
        x = F.elu(self.g2(x, ei)); x = F.dropout(x, p=self.dropout, training=self.training); x = self.n2(x)
        x = global_mean_pool(x, batch)
        return self.out(x)

class TinyGCN(nn.Module):
    def __init__(self, in_ch, hid, out_ch, dropout=0.4):
        super().__init__(); assert PYG, "Install torch-geometric"
        self.pre = nn.Sequential(nn.Linear(in_ch, hid), nn.ReLU(True), nn.BatchNorm1d(hid))
        self.g1 = GCNConv(hid, hid); self.n1 = nn.BatchNorm1d(hid)
        self.g2 = GCNConv(hid, hid); self.n2 = nn.BatchNorm1d(hid)
        self.out = nn.Linear(hid, out_ch); self.dropout = dropout

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        if batch is None: batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = self.pre(x)
        x = F.relu(self.g1(x, ei)); x = F.dropout(x, p=self.dropout, training=self.training); x = self.n1(x)
        x = F.relu(self.g2(x, ei)); x = F.dropout(x, p=self.dropout, training=self.training); x = self.n2(x)
        x = global_mean_pool(x, batch)
        return self.out(x)
