"""Fixed latents and noise for paired dev-transition evaluation (the same draw for every checkpoint)."""


from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def replay_evaluation_inputs(model, fixture):
    """Freeze each row's VAE target and actual native noise draw for comparisons.

    Conditioning is rebuilt normally, including the selected action chunk.
    Only evaluation uses these CPU tensor copies; training keeps the native path.
    """
    encode, draw = model.encode, model.draw_training_sigma_and_epsilon

    def encoded(state):
        if "latents" not in fixture:
            fixture["latents"] = encode(state).detach().cpu().clone()
        return fixture["latents"].to(device=state.device).clone()

    def noise(shape, condition):
        if "epsilon" not in fixture:
            sigma, epsilon = draw(shape, condition)
            fixture["sigma"] = sigma.detach().cpu().clone()
            fixture["epsilon"] = epsilon.detach().cpu().clone()
        if tuple(shape) != tuple(fixture["epsilon"].shape):
            raise AssertionError("Evaluation fixture latent shape changed")
        return tuple(fixture[key].to(device=model.tensor_kwargs["device"]).clone()
                     for key in ("sigma", "epsilon"))

    with patch.object(model, "encode", encoded), patch.object(model, "draw_training_sigma_and_epsilon", noise):
        yield
