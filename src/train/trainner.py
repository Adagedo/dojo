import torch
from matplotlib import pyplot as plt


class Training:
    def __init__(self, config, model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):

        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.num_epochs = num_epochs
        self.eval_freq = eval_freq
        self.eval_iter = eval_iter
        self.start_context = start_context
        self.tokenizer = tokenizer


    def calc_loss_batch(self, input_batch, target_batch, model, device):

        input_batch, target_batch = input_batch.to(device), target_batch.to(device)
        logits = model(input_batch)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())

        return loss

    def calculate_loss_loader(self, data_loader, model, device, number_batches=None):

        total_loss = 0
        if len(data_loader) == 0:
            return float("nan")
        elif number_batches is None:
            number_batches = len(data_loader)
        else:
            number_batches = min(number_batches, len(data_loader))
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if i < number_batches:
                loss = self.calc_loss_batch(input_batch, target_batch, model, device)
                total_loss += loss.item()
            else:
                break

        return total_loss / number_batches

    def evaluate_model(self, model, train_loader, val_loader, device, eval_iter):

        self.model.eval()
        with torch.no_grad():
            train_loss = self.calculate_loss_loader(train_loader, model, device, number_batches=eval_iter)
            validation_loss = self.calculate_loss_loader(val_loader, model, device, number_batches=eval_iter)
        self.model.train()

        return train_loss, validation_loss


    def train(self):

        train_losses, validation_losses, track_tokens_seen= [], [], []

        token_seen, global_step = 0, -1

        for epoch in range(self.num_epochs):
            self.model.train()

            for input_batch, target_batch in self.train_loader:
                self.optimizer.zero_grad()
                loss = self.calc_loss_batch(input_batch, target_batch, self.model, self.device)
                loss.backward()
                self.optimizer.step()
                token_seen += input_batch.numel()
                global_step += 1

                if global_step % self.eval_freq == 0:

                    train_loss, val_loss = self.evaluate_model(self.model, self.train_loader,
                                                               self.val_loader, self.device, self.eval_iter)

                    train_loss.append(train_loss)
                    validation_losses.append(val_loss)
                    track_tokens_seen.append(token_seen)

                    print(f"EPOCH: {epoch + 1} || step: {global_step: .4f} || Train loss: {train_loss: .4f} || validation loss: {val_loss: .4f}")


        return train_losses, validation_losses, track_tokens_seen

    def plot_losses(self, epochs_seen, tokens_seen, train_losses, validation_losses):

        fig, ax1 = plt.subplot()

        ax1.plot(epochs_seen, train_losses, label="Training loss")
        ax1.plot(epochs_seen, validation_losses, linestyle="-.", label="Validation loss")
        ax1.set_xlabel("Epochs")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper right")

        ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
        ax2.plot(tokens_seen, train_losses, alpha=0)  # Invisible plot for aligning ticks
        ax2.set_xlabel("Tokens seen")

        fig.tight_layout()
        # plt.show()



