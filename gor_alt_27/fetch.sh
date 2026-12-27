#!/bin/bash
set -eu
cd "$(dirname "$0")"
get(){ test -s "$1" || (curl -fsSL --retry 1 -A 'ITMO-NIR/1.0 (academic GIS)' "${@:2}" -o "$1.part" && mv "$1.part" "$1"); }
get nom.json -G https://nominatim.openstreetmap.org/search --data-urlencode 'q=городской округ Горно-Алтайск' -d 'format=json&polygon_geojson=1'
for t in N51E085 N51E086; do get $t.gz https://s3.amazonaws.com/elevation-tiles-prod/skadi/N51/$t.hgt.gz; done
get osm.json -G https://overpass-api.de/api/interpreter --data-urlencode 'data=[out:json][timeout:100][bbox:51.85,85.85,52.015,86.095];(way[building];way[waterway~"^(river|stream)$"];way[natural=water];);out geom;'
