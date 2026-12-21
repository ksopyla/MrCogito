#!/bin/bash
# The Elastic IPs that EFA nodes use for internet access (launch.sh MC_EFA=1 tags them Purpose=mc-efa and reuses a
# free one before allocating). A free (unassociated) address costs $0.005/h: release them when the multi-node work ends.
# Usage: bash infra/aws/efa_ips.sh [list|release]   (release frees only the addresses not attached to a node)
set -euo pipefail
source "$(dirname "$0")/env.sh"
case "${1:-list}" in
  list) aws ec2 describe-addresses --filters Name=tag:Purpose,Values=mc-efa \
          --query 'Addresses[].[PublicIp,AllocationId,InstanceId]' --output text ;;
  release)
    for A in $(aws ec2 describe-addresses --filters Name=tag:Purpose,Values=mc-efa \
                 --query 'Addresses[?AssociationId==null].AllocationId' --output text); do
      aws ec2 release-address --allocation-id "$A" && echo "released $A"
    done ;;
  *) echo "usage: $0 [list|release]"; exit 2 ;;
esac
