import lightning as L


class DummyMaskGenerator(L.LightningModule):
    INPUT_TYPE = 'data'


    def __init__(self):
        super(DummyMaskGenerator, self).__init__()
        self.forward_mask = self.forward

    def forward(self, x, padding_mask=None, native_attention_mask=None):
        return native_attention_mask