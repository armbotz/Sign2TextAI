class BaseRunner:
    def __init__(self, model, optimizer=None, scheduler=None, checkpointer=None, callbacks=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.checkpointer = checkpointer
        self.callbacks = callbacks or []
        
        self.epoch = 0
        self.global_step = 0
        self.latest_metric = None

    def fit(self, train_loader, val_loader, num_epochs):
        self._on_train_start()
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            self._on_epoch_start()
            
            self.train_epoch(train_loader)
            self.validate(val_loader)
            
            self._on_epoch_end()
            
        self._on_train_end()

    def train_epoch(self, loader): raise NotImplementedError
    def validate(self, loader): raise NotImplementedError

    def _on_train_start(self):
        for cb in self.callbacks: cb.on_train_start(self)
    def _on_epoch_start(self):
        for cb in self.callbacks: cb.on_epoch_start(self)
    def _on_epoch_end(self):
        for cb in self.callbacks: cb.on_epoch_end(self)
    def _on_train_end(self):
        for cb in self.callbacks: cb.on_train_end(self)
