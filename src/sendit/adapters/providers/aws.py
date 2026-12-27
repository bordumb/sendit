"""Machines on Amazon EC2, on demand or spot."""

from __future__ import annotations

import base64
import json
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ...domain.primitives import DomainModel, tuples
from ...domain.target import Target
from ...ports.nodes import (
    NodeReport,
    NodeRequest,
    NodeState,
    NotCreatedError,
    Offer,
    Protections,
)
from ..agent.remote import AgentStart, Installer, make_key, ssh_reach
from ..aws.api import AwsApi, AwsError
from ..aws.keys import KeySource
from .common import hard_stop_seconds

TYPES = {
    ("T4", 1): "g4dn.xlarge",
    ("T4", 4): "g4dn.12xlarge",
    ("A10G", 1): "g5.xlarge",
    ("A10G", 4): "g5.12xlarge",
    ("A10G", 8): "g5.48xlarge",
    ("L4", 1): "g6.xlarge",
    ("L4", 4): "g6.12xlarge",
    ("L4", 8): "g6.48xlarge",
    ("L40S", 1): "g6e.xlarge",
    ("L40S", 4): "g6e.12xlarge",
    ("L40S", 8): "g6e.48xlarge",
    ("A100-40GB", 8): "p4d.24xlarge",
    ("A100", 8): "p4de.24xlarge",
    ("H100", 1): "p5.4xlarge",
    ("H100", 8): "p5.48xlarge",
    ("H200", 8): "p5en.48xlarge",
}
_UBUNTU = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
_WITH_DRIVER = (
    "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
)
# These pass with time, or with another size, zone or price.
_FULL = {
    "InsufficientInstanceCapacity",
    "InsufficientHostCapacity",
    "InstanceLimitExceeded",
    "VcpuLimitExceeded",
    "MaxSpotInstanceCountExceeded",
    "SpotMaxPriceTooLow",
    "Unsupported",
}
# Shutting down ends the instance, because it is created with that behaviour.
_LEAVE = "sudo shutdown -h now"
_FIRST_BOOT = """#!/bin/bash
shutdown -P +{minutes}
"""


class AwsOptions(DomainModel):
    """The `[options]` table of an AWS target."""

    image: str | None = None
    user: str = "ubuntu"
    subnets: tuple[str, ...] = ()
    security_groups: tuple[str, ...] = ()
    ssh_from: str | None = None
    private_address: bool = False


class AwsProvider:
    """Rents instances, starts an agent on each over SSH, and terminates them."""

    def __init__(
        self,
        keys: KeySource,
        state: Path,
        *,
        region: str | None = None,
        scheduler_role: str | None = None,
        endpoint: str | None = None,
        ssh: str = "ssh",
        installer: Installer | None = None,
        patience: float = 1.0,
    ) -> None:
        """Connect to one region.

        `scheduler_role` is the ARN of a role that EventBridge Scheduler may use to terminate
        instances. With it, AWS itself ends each machine on time.
        """
        self._api = AwsApi(keys, region or "us-east-1", endpoint=endpoint, patience=patience)
        self._state = state
        self._role = scheduler_role
        self._ssh = ssh
        self._installer = installer or Installer()

    def protections(self, target: Target) -> Protections:
        """Each machine shuts itself down. AWS does it too when a scheduler role is set."""
        del target
        note = (
            "AWS terminates each machine on a schedule"
            if self._role
            else "each machine shuts itself down. For a timer at AWS as well, set scheduler_role"
        )
        return Protections(
            paid=True, provider_timer=self._role is not None, provider_timer_note=note
        )

    # Prices

    def offers(self, target: Target) -> tuple[Offer, ...]:
        """Report the price of every size the target allows. AWS does not report stock."""
        found = []
        for gpus in target.sizes:
            kind = _type(target, gpus)
            if kind is None:
                text = f"AWS has no machine with {gpus} × {target.node.gpu}"
                found.append(Offer(gpus=gpus, stock="none", detail=text))
                continue
            price = self._spot_price(kind) if target.spot else self._price(kind)
            detail = f"{kind} spot" if target.spot else kind
            found.append(Offer(gpus=gpus, hourly_usd=price, detail=detail))
        return tuple(found)

    def _spot_price(self, kind: str) -> float | None:
        fields = {
            "InstanceType": [kind],
            "ProductDescription": ["Linux/UNIX"],
            "StartTime": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        root = self._api.ec2("DescribeSpotPriceHistory", fields)
        prices = [float(item.text or 0) for item in root.iter("spotPrice")]
        # Which zone we get is not known yet, so the highest price is the honest one.
        return max(prices, default=None)

    def _price(self, kind: str) -> float | None:
        wanted = {
            "instanceType": kind,
            "regionCode": self._api.region,
            "operatingSystem": "Linux",
            "tenancy": "Shared",
            "preInstalledSw": "NA",
            "capacitystatus": "Used",
        }
        filters = [{"Type": "TERM_MATCH", "Field": k, "Value": v} for k, v in wanted.items()]
        body = {"ServiceCode": "AmazonEC2", "Filters": filters, "FormatVersion": "aws_v1"}
        try:
            # The price list is served from a few regions only, and covers all of them.
            data = self._api.json(
                "pricing", "AWSPriceListService.GetProducts", body, region="us-east-1"
            )
        except AwsError as exc:
            if exc.code.startswith("AccessDenied"):
                return None
            raise
        prices = [
            float(part["pricePerUnit"]["USD"])
            for item in data["PriceList"]
            for term in json.loads(item)["terms"].get("OnDemand", {}).values()
            for part in term["priceDimensions"].values()
        ]
        return max(prices, default=None) or None

    # Creating

    def request(self, request: NodeRequest) -> None:
        """Start an instance for each name.

        Raises:
            NotCreatedError: Gives a reason for each instance that was not started.
            ValueError: If the target asks for something AWS cannot do.
        """
        target = request.target
        options = AwsOptions.model_validate(tuples(target.options))
        if request.environment.image:
            raise ValueError("AWS machines cannot use environment.image. Use environment.lock")
        kind = _type(target, target.node.gpus)
        if kind is None:
            raise ValueError(f"set node.size to an EC2 type with {target.node.gpus} GPUs")
        groups = self._groups(options)
        there = {name for name, _ in self._instances(list(request.names))}
        needs_uv = request.environment.lock is not None
        refused: dict[str, str] = {}
        full: dict[str, str] = {}

        def create(name: str) -> None:
            self._installer.expect(name, AgentStart(request.lease_seconds, _LEAVE, needs_uv))
            try:
                self._create(name, request, options, kind, groups)
            except AwsError as exc:
                (full if exc.code in _FULL else refused)[name] = str(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(create, [name for name in request.names if name not in there]))
        if refused or full:
            raise NotCreatedError(refused, full)

    def _groups(self, options: AwsOptions) -> tuple[str, ...]:
        if options.security_groups:
            return options.security_groups
        if options.ssh_from is None:
            raise ValueError(
                "set options.security_groups to a group that allows SSH from the coordinator, "
                'or options.ssh_from = "203.0.113.7/32" to let sendit create one'
            )
        name = "sendit"
        found = self._api.ec2(
            "DescribeSecurityGroups", {"Filter": [{"Name": "group-name", "Value": [name]}]}
        )
        group = found.findtext(".//groupId")
        if group is None:
            text = "SSH to machines started by sendit"
            made = self._api.ec2(
                "CreateSecurityGroup", {"GroupName": name, "GroupDescription": text}
            )
            group = made.findtext("groupId") or ""
            # Machines of one job talk to each other on any port.
            inside = {"IpProtocol": "-1", "Groups": [{"GroupId": group}]}
            self._allow(group, inside)
        ssh = {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22}
        self._allow(group, {**ssh, "IpRanges": [{"CidrIp": options.ssh_from}]})
        return (group,)

    def _allow(self, group: str, rule: dict[str, Any]) -> None:
        fields = {"GroupId": group, "IpPermissions": [rule]}
        try:
            self._api.ec2("AuthorizeSecurityGroupIngress", fields)
        except AwsError as exc:
            if exc.code != "InvalidPermission.Duplicate":
                raise

    def _create(
        self,
        name: str,
        request: NodeRequest,
        options: AwsOptions,
        kind: str,
        groups: tuple[str, ...],
    ) -> None:
        target = request.target
        seconds = hard_stop_seconds(target, request.lease_seconds)
        public_key = make_key(self._state / "ssh_key")
        script = _FIRST_BOOT.format(minutes=round(seconds / 60))
        script += (
            f"home=$(getent passwd {options.user} | cut -d: -f6); mkdir -p $home/.ssh\n"
            f"echo '{public_key}' >> $home/.ssh/authorized_keys\n"
            f"chown -R {options.user}: $home/.ssh; chmod 700 $home/.ssh\n"
            "chmod 600 $home/.ssh/authorized_keys\n"
        )
        image = options.image or f"resolve:ssm:{_WITH_DRIVER if target.node.gpus else _UBUNTU}"
        tags = [
            {"Key": "Name", "Value": name},
            {"Key": "sendit", "Value": request.owner},
            {"Key": "sendit-user", "Value": options.user},
            {"Key": "sendit-private", "Value": str(options.private_address).lower()},
        ]
        fields: dict[str, Any] = {
            "MinCount": 1,
            "MaxCount": 1,
            "InstanceType": kind,
            "ImageId": image,
            "UserData": base64.b64encode(script.encode()).decode(),
            "InstanceInitiatedShutdownBehavior": "terminate",
            "MetadataOptions": {"HttpTokens": "required"},
            "BlockDeviceMapping": [
                {
                    "DeviceName": "/dev/sda1",
                    "Ebs": {
                        "VolumeSize": target.node.disk_gb,
                        "VolumeType": "gp3",
                        "DeleteOnTermination": True,
                    },
                }
            ],
            "TagSpecification": [
                {"ResourceType": "instance", "Tag": tags},
                {"ResourceType": "volume", "Tag": tags[:2]},
            ],
            "SecurityGroupId": groups,
        }
        if target.spot:
            most = target.lease.hourly(target.node.gpus) if target.lease else None
            spot = {
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "terminate",
                "MaxPrice": None if most is None else f"{most:.4f}",
            }
            fields["InstanceMarketOptions"] = {"MarketType": "spot", "SpotOptions": spot}
        subnets = options.subnets or (None,)
        for index, subnet in enumerate(subnets):
            # The same token returns the same instance instead of a second one.
            token = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}/{subnet}"))
            try:
                root = self._api.ec2(
                    "RunInstances", {**fields, "ClientToken": token, "SubnetId": subnet}
                )
                break
            except AwsError as exc:
                if exc.code not in _FULL or index == len(subnets) - 1:
                    raise
        number = root.findtext(".//instanceId") or ""
        if self._role:
            try:
                self._schedule(name, number, seconds)
            except AwsError:
                # Without its timer this machine would break what `protections` promised.
                self._api.ec2("TerminateInstances", {"InstanceId": [number]})
                raise

    def _schedule(self, name: str, number: str, seconds: float) -> None:
        end = datetime.now(UTC) + timedelta(seconds=seconds)
        body = {
            "ClientToken": str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
            "ScheduleExpression": f"at({end:%Y-%m-%dT%H:%M:%S})",
            "ScheduleExpressionTimezone": "UTC",
            "FlexibleTimeWindow": {"Mode": "OFF"},
            "ActionAfterCompletion": "DELETE",
            "Target": {
                "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": self._role,
                "Input": json.dumps({"InstanceIds": [number]}),
            },
        }
        try:
            self._api.rest("scheduler", "POST", f"/schedules/{name}", body)
        except AwsError as exc:
            if exc.code != "ConflictException":
                raise

    # Looking and deleting

    def _instances(self, names: Sequence[str]) -> list[tuple[str, ET.Element]]:
        """List instances that still exist, by name. A `*` in a name matches anything."""
        found: list[tuple[str, ET.Element]] = []
        states = ["pending", "running", "stopping", "stopped"]
        for start in range(0, len(names), 100):
            filters = [
                {"Name": "tag:Name", "Value": list(names[start : start + 100])},
                {"Name": "instance-state-name", "Value": states},
            ]
            following = None
            while True:
                fields = {"Filter": filters, "MaxResults": 1000, "NextToken": following}
                root = self._api.ec2("DescribeInstances", fields)
                for item in root.iterfind("reservationSet/item/instancesSet/item"):
                    found.append((_tags(item).get("Name", ""), item))
                following = root.findtext("nextToken")
                if not following:
                    break
        return found

    def describe(self, names: Sequence[str]) -> dict[str, NodeReport]:
        """Report on instances, installing the agent on each once it answers."""
        return {name: self._describe(name, item) for name, item in self._instances(names)}

    def _describe(self, name: str, item: ET.Element) -> NodeReport:
        report = _report(name, item)
        if item.findtext("instanceState/name") != "running":
            return report
        tags, private = _tags(item), item.findtext("privateIpAddress") or ""
        inside = tags.get("sendit-private") == "true"
        host = private if inside else item.findtext("ipAddress")
        if not host:
            text = "it has no public address. Set options.private_address if that is on purpose"
            return report.model_copy(update={"detail": text})
        reach = ssh_reach(
            host,
            None,
            tags.get("sendit-user", "ubuntu"),
            known_hosts=self._state / "known_hosts" / name,
            identity=self._state / "ssh_key",
            program=self._ssh,
        )
        return self._installer.report(report.model_copy(update={"address": private or host}), reach)

    def release(self, names: Sequence[str]) -> None:
        """Terminate instances by name, and drop their timers."""
        if not names:
            return
        numbers = [item.findtext("instanceId") or "" for _, item in self._instances(names)]
        if numbers:
            self._api.ec2("TerminateInstances", {"InstanceId": numbers})
        for name in names:
            if self._role:
                try:
                    self._api.rest("scheduler", "DELETE", f"/schedules/{name}")
                except AwsError as exc:
                    if exc.code != "ResourceNotFoundException":
                        raise
            self._installer.forget(name)
            (self._state / "known_hosts" / name).unlink(missing_ok=True)

    def list_owned(self, prefix: str) -> list[NodeReport]:
        """List instances under our names. A stopped one still costs money, so it counts."""
        return [_report(name, item) for name, item in self._instances([f"{prefix}*"])]


def _type(target: Target, gpus: int) -> str | None:
    node = target.node
    if node.size:
        return node.size
    if gpus:
        return TYPES.get((node.gpu or "", gpus))
    return _processor_type(node.cpus or 2, node.memory_gb or 0)


def _processor_type(cpus: int, memory_gb: float) -> str | None:
    """Return the smallest machine without GPUs that is big enough."""
    sizes = [(2, "large"), (4, "xlarge"), (8, "2xlarge"), (16, "4xlarge"), (32, "8xlarge")]
    sizes += [(48, "12xlarge"), (64, "16xlarge"), (96, "24xlarge")]
    for count, size in sizes:
        for family, each in (("c7i", 2), ("m7i", 4), ("r7i", 8)):
            if count >= cpus and count * each >= memory_gb:
                return f"{family}.{size}"
    return None


def _tags(item: ET.Element) -> dict[str, str]:
    return {t.findtext("key", ""): t.findtext("value", "") for t in item.iterfind("tagSet/item")}


def _report(name: str, item: ET.Element) -> NodeReport:
    state = item.findtext("instanceState/name") or "unknown"
    return NodeReport(
        name=name,
        state=NodeState.PENDING if state in ("pending", "running") else NodeState.FAILED,
        reference=item.findtext("instanceId") or "",
        detail=f"AWS says {state}",
    )
