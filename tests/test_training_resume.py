"""Check exact optimizer/RNG/scheduler restoration on a tiny CPU model."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_demo import load_progress, save_progress


class TestTrainingResume(unittest.TestCase):
    def test_resume_matches_uninterrupted_next_step(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1], gamma=.1)
        generator = torch.Generator().manual_seed(17)

        def step(model, optimizer, scheduler, generator):
            indices = torch.randperm(4, generator=generator)
            x = torch.randn(4, 3)[indices]
            y = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x) - y).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
            return indices

        step(model, optimizer, scheduler, generator)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save_progress(folder, {'fingerprint': 'fixture', 'epoch': 1,
                                  'net': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                  'scheduler': scheduler.state_dict(), 'torch_rng': torch.get_rng_state(),
                                  'shuffle_rng': generator.get_state()}, 'fixture')
            continuous_order = step(model, optimizer, scheduler, generator)
            expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
            recovered = load_progress(folder, 'fixture')
            resumed = torch.nn.Linear(3, 2)
            resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=.01)
            resumed_scheduler = torch.optim.lr_scheduler.MultiStepLR(resumed_optimizer, milestones=[1], gamma=.1)
            resumed_generator = torch.Generator()
            resumed.load_state_dict(recovered['net'])
            resumed_optimizer.load_state_dict(recovered['optimizer'])
            resumed_scheduler.load_state_dict(recovered['scheduler'])
            torch.set_rng_state(recovered['torch_rng'])
            resumed_generator.set_state(recovered['shuffle_rng'])
            resumed_order = step(resumed, resumed_optimizer, resumed_scheduler, resumed_generator)
            torch.testing.assert_close(continuous_order, resumed_order, rtol=0, atol=0)
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
            self.assertEqual(resumed_optimizer.param_groups[0]['lr'], optimizer.param_groups[0]['lr'])

    def test_reject_altered_checkpoint_and_wrong_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save_progress(folder, {'fingerprint': 'fixture', 'epoch': 1, 'value': torch.tensor([1.])}, 'fixture')
            with self.assertRaises(ValueError):
                load_progress(folder, 'different')
            with (folder / 'progress-1.pt').open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaises(ValueError):
                load_progress(folder, 'fixture')


if __name__ == '__main__':
    unittest.main()
