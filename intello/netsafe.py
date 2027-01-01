"""SSRF guard for outbound URLs (callbacks, input refs).

Resolves the host and checks every address. Policy (INTELLO_CALLBACK_POLICY):
  lan     (default) LAN and loopback targets are fine; link-local (cloud metadata,
          169.254.0.0/16), multicast, unspecified and reserved addresses are refused.
  strict  also refuse private and loopback addresses unless allow-listed in
          INTELLO_CALLBACK_ALLOW (comma-separated hostnames, IPs or CIDRs).
"""
import ipaddress
import os
import socket
from urllib.parse import urlparse


class UnsafeURL(ValueError):
    pass


def _allowed(host: str, ip) -> bool:
    for item in (x.strip() for x in os.environ.get("INTELLO_CALLBACK_ALLOW", "").split(",")):
        if not item:
            continue
        if item.lower() == host.lower():
            return True
        try:
            if ip in ipaddress.ip_network(item, strict=False):
                return True
        except ValueError:
            continue
    return False


def check_url(url: str, resolve=socket.getaddrinfo) -> None:
    """Raise UnsafeURL unless the URL is http(s) and every resolved address is public (or allow-listed)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise UnsafeURL("only http(s) URLs are allowed")
    host = p.hostname
    try:
        infos = resolve(host, p.port or (443 if p.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise UnsafeURL(f"cannot resolve {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise UnsafeURL(f"{host} resolves to a link-local, multicast or reserved address")
        strict = os.environ.get("INTELLO_CALLBACK_POLICY", "lan") == "strict"
        if strict and (ip.is_private or ip.is_loopback) and not _allowed(host, ip):
            raise UnsafeURL(f"{host} resolves to a private address; add it to INTELLO_CALLBACK_ALLOW to permit")
