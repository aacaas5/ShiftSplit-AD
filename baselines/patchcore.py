from pathlib import Path

import torch


class DINOPatchCore:
    """
    A lightweight PatchCore-style baseline using DINO patch features.

    This is intentionally called PatchCore-style rather than canonical
    PatchCore because we reuse DINOv2 patch features instead of the
    original CNN feature hierarchy.
    """

    def __init__(
        self,
        coreset_fraction=0.01,
        projection_dim=64,
        seed=42,
        device=None,
    ):
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.coreset_fraction = coreset_fraction
        self.projection_dim = projection_dim
        self.seed = seed

        self.memory_bank = None


    # ========================================================
    # Random projection
    # ========================================================

    def random_projection(
        self,
        features,
    ):
        """
        Reduce feature dimension before coreset selection.

        Example:

            [53504, 384]

        becomes approximately:

            [53504, 64]

        The original 384-dimensional features are still kept.
        Projection is only used to make coreset selection faster.
        """

        generator = torch.Generator(
            device=features.device
        )

        generator.manual_seed(
            self.seed
        )

        projection = torch.randn(
            features.shape[1],
            self.projection_dim,
            generator=generator,
            device=features.device,
        )

        projection = projection / (
            self.projection_dim ** 0.5
        )

        return features @ projection


    # ========================================================
    # Greedy farthest-point coreset
    # ========================================================

    def select_coreset(
        self,
        features,
    ):
        """
        Select representative normal patch features.

        We use greedy farthest-point selection.

        Start with one patch.

        Then repeatedly choose the patch that is farthest from
        everything already selected.
        """

        features = (
            features
            .float()
            .to(self.device)
        )

        number_of_features = (
            features.shape[0]
        )

        coreset_size = max(
            1,
            int(
                number_of_features
                *
                self.coreset_fraction
            )
        )

        print(
            "Original memory size:",
            number_of_features
        )

        print(
            "Target coreset size:",
            coreset_size
        )


        # ----------------------------------------------------
        # Reduce dimension for faster selection
        # ----------------------------------------------------

        projected = self.random_projection(
            features
        )


        # ----------------------------------------------------
        # Start from one deterministic feature
        # ----------------------------------------------------

        selected_indices = [
            0
        ]


        first_feature = (
            projected[0:1]
        )


        minimum_distances = torch.cdist(
            projected,
            first_feature,
        ).squeeze(1)


        # ----------------------------------------------------
        # Greedy selection
        # ----------------------------------------------------

        for step in range(
            1,
            coreset_size
        ):

            next_index = torch.argmax(
                minimum_distances
            ).item()


            selected_indices.append(
                next_index
            )


            new_feature = (
                projected[
                    next_index:
                    next_index + 1
                ]
            )


            new_distances = torch.cdist(
                projected,
                new_feature,
            ).squeeze(1)


            minimum_distances = torch.minimum(
                minimum_distances,
                new_distances,
            )


            if (
                step % 50 == 0
                or step == coreset_size - 1
            ):
                print(
                    f"Coreset selection: "
                    f"{step + 1}/"
                    f"{coreset_size}"
                )


        selected_indices = torch.tensor(
            selected_indices,
            dtype=torch.long,
            device=self.device,
        )


        # ----------------------------------------------------
        # Important:
        #
        # We return ORIGINAL 384-dimensional features.
        # ----------------------------------------------------

        coreset = features[
            selected_indices
        ]


        return (
            coreset
            .detach()
            .cpu()
        )


    # ========================================================
    # Build memory
    # ========================================================

    def build_memory(
        self,
        normal_memory,
    ):

        self.memory_bank = self.select_coreset(
            normal_memory
        )

        return self.memory_bank


    # ========================================================
    # Save
    # ========================================================

    def save_memory(
        self,
        path,
    ):

        if self.memory_bank is None:
            raise RuntimeError(
                "PatchCore memory has not been built."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            self.memory_bank,
            path,
        )


    # ========================================================
    # Load
    # ========================================================

    def load_memory(
        self,
        path,
    ):

        self.memory_bank = torch.load(
            path,
            map_location="cpu",
        )

        return self.memory_bank


    # ========================================================
    # Score test features
    # ========================================================

    def score(
        self,
        test_features,
    ):

        if self.memory_bank is None:
            raise RuntimeError(
                "PatchCore memory is not loaded."
            )


        test_features = (
            test_features
            .float()
            .cpu()
        )

        memory = (
            self.memory_bank
            .float()
            .cpu()
        )


        distances = torch.cdist(
            test_features,
            memory,
            p=2,
        )


        patch_scores = torch.min(
            distances,
            dim=1,
        ).values


        return patch_scores