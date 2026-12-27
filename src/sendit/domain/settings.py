"""The `sendit.toml` file: where the coordinator, the store and the providers are."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field, model_validator

from .primitives import DomainModel, PluginName, tuples


class CoordinatorSettings(DomainModel):
    """A coordinator to connect to, or a host to create one on."""

    url: str | None = None
    host: PluginName | None = None
    credential: str | None = None
    address: str | None = None
    region: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_way(self) -> Self:
        if self.url is not None and self.host is not None:
            raise ValueError("[coordinator] takes either url or host, not both")
        if self.url is not None and self.credential is None:
            raise ValueError("[coordinator] with a url needs a credential")
        return self


class StoreSettings(DomainModel):
    """Where files are kept."""

    url: str
    endpoint: str | None = None
    region: str = "us-east-1"
    credential: str = "ambient"


class ProviderSettings(DomainModel):
    """How to reach one provider."""

    credential: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class SenditSettings(DomainModel):
    """Everything in `sendit.toml`."""

    owner: str | None = None
    coordinator: CoordinatorSettings | None = None
    store: StoreSettings | None = None
    providers: dict[PluginName, ProviderSettings] = Field(default_factory=dict)
    helpers: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> SenditSettings:
        """Parse plain TOML data."""
        return cls.model_validate(tuples(raw))

    def references(self) -> dict[str, str]:
        """Return every credential reference the coordinator needs, by where it is used."""
        found: dict[str, str] = {}
        if self.store is not None:
            found["store"] = self.store.credential
        for name, provider in self.providers.items():
            if provider.credential is not None:
                found[f"providers.{name}"] = provider.credential
        return found
