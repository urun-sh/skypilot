"""Behavioral tests for the MassedCompute lane outside the client: the
catalog fetcher's row selection, the zero-stock cross-check, and the
provisioner's launch decisions (productName passthrough, the image-id
re-resolve, the SSH-key registration by name).

These exercise actual calls with fixtures/mocks — not source-text
inspection — so a regression fails with a behavior mismatch.
"""

import unittest
from unittest import mock

from sky.catalog.data_fetchers import fetch_massed
from sky.provision.massed import instance as provision
from sky.provision.massed import utils


def _product(name='gpu_1x_pro_6000_blackwell',
             description='1x RTX PRO 6000 (96GB)',
             cents=219,
             vcpu=16,
             ram_gib=144,
             storage_gb=725,
             capacity=19,
             regions=('us-east-1', 'us-central-9')):
    """One gpu_inventory entry in the live API's shape (recorded
    2026-10-21: the products' specs carry SYSTEM RAM, not GPU RAM — the
    per-GPU vram is parsed from the description's '(96GB)')."""
    return {
        'instance_type': {
            'name': name,
            'description': description,
            'price_cents_per_hour': cents,
            'specs': {
                'vcpu_count': vcpu,
                'memory_gib': ram_gib,
                'storage_gb': storage_gb,
            },
        },
        'regions_with_capacity_available': [{
            'name': r,
            'description': r
        } for r in regions],
        'capacity_available': capacity,
    }


def _inventory(**overrides):
    base = {'gpu_1x_pro_6000_blackwell': _product()}
    base.update(overrides)
    return base


class TestFetcherRows(unittest.TestCase):
    """iter_rows: the (product, region) rows the lane will actually rent."""

    def _rows(self, inventory):
        # CSV_COLUMNS order: InstanceType, AcceleratorName, AcceleratorCount,
        # vCPUs, MemoryGiB, Price, Region, GpuInfo, SpotPrice, AvailableUnits.
        return {(r[0], r[6]): r for r in fetch_massed.iter_rows(inventory)}

    def test_pro_6000_blackwell_row_matches_live_market(self):
        # The MEASURED bucket (live probe 2026-10-21): $2.19/hr whole box,
        # capacity 19, us-east-1 + us-central-9 — the lane's target SKU.
        rows = self._rows(_inventory())
        self.assertEqual(len(rows), 2)  # one row per region
        us_east = rows[('gpu_1x_pro_6000_blackwell', 'us-east-1')]
        self.assertEqual(us_east[1], 'RTXPRO6000')  # the family token
        self.assertEqual(us_east[2], 1)  # AcceleratorCount
        self.assertEqual(us_east[5], 2.19)  # Price: 219 cents -> $2.19
        self.assertIn('98304', us_east[7])  # 96 GiB vram in MiB (GpuInfo)
        self.assertEqual(us_east[9], 19)  # AvailableUnits
        self.assertEqual(us_east[3], 16)  # vCPUs
        self.assertEqual(us_east[4], 144)  # system RAM GiB

    def test_cpu_products_never_yield_rows(self):
        # gpu_<N>x_<slug> is the GPU grammar; cpu_* products must not
        # match (they carry no accelerator token).
        rows = list(
            fetch_massed.iter_rows({
                'cpu_16_small': {
                    'instance_type': {
                        'name': 'cpu_16_small',
                        'description': '16 vCPU',
                        'price_cents_per_hour': 10,
                        'specs': {
                            'vcpu_count': 16,
                            'memory_gib': 32,
                            'storage_gb': 100
                        },
                    },
                    'regions_with_capacity_available': [{
                        'name': 'us-east-1',
                        'description': 'us-east-1'
                    }],
                    'capacity_available': 5,
                },
            }))
        self.assertEqual(rows, [])

    def test_zero_capacity_product_is_skipped(self):
        # A sold-out product is a fact, not a row: capacity 0 prices nothing.
        rows = list(
            fetch_massed.iter_rows(
                _inventory(
                    **{
                        'gpu_8x_pro_6000_blackwell': _product(
                            name='gpu_8x_pro_6000_blackwell',
                            cents=1752,
                            capacity=0,
                            regions=())
                    })))
        product_names = {r[0] for r in rows}
        self.assertNotIn('gpu_8x_pro_6000_blackwell', product_names)
        self.assertEqual(product_names, {'gpu_1x_pro_6000_blackwell'})

    def test_variant_products_collapse_to_one_row_per_family_region(self):
        # The exactly-one-SKU contract (measured live 2026-10-22): the
        # vendor's _low_storage variant is the SAME 96GB Blackwell with
        # less disk; two rows for (RTXPRO6000, 1, region) made the
        # runner's SKU pin refuse the whole lane. The runner pins the
        # _low_storage names, so that variant wins where it is stocked,
        # the base wins over any other variant, and every region keeps
        # exactly ONE row.
        inventory = _inventory(
            **{
                'gpu_1x_pro_6000_blackwell_low_storage': _product(
                    name='gpu_1x_pro_6000_blackwell_low_storage',
                    storage_gb=350,
                    regions=('us-east-1',)),
                'gpu_1x_pro_6000_blackwell_high_ram': _product(
                    name='gpu_1x_pro_6000_blackwell_high_ram',
                    regions=('us-central-9',)),
            })
        rows = list(fetch_massed.iter_rows(inventory))
        per_region = {r[6]: r[0] for r in rows}
        self.assertEqual(per_region.get('us-east-1'),
                         'gpu_1x_pro_6000_blackwell_low_storage')
        self.assertEqual(per_region.get('us-central-9'),
                         'gpu_1x_pro_6000_blackwell')
        self.assertEqual(len(rows), 2)

    def test_low_storage_products_emit_their_own_name_at_every_count(self):
        # Live 2026-12-09: the base 1x in us-east-1 only; every count of
        # the _low_storage product in us-east-7 (Raleigh).
        inventory = {
            'gpu_1x_pro_6000_blackwell': _product(regions=('us-east-1',))
        }
        for count, cents, capacity in ((1, 219, 49), (2, 438, 24), (4, 876, 12),
                                       (8, 1752, 6)):
            name = f'gpu_{count}x_pro_6000_blackwell_low_storage'
            inventory[name] = _product(
                name=name,
                description=f'{count}x RTX PRO 6000 (96GB)',
                cents=cents,
                storage_gb=350 * count,
                capacity=capacity,
                regions=('us-east-7',))
        rows = self._rows(inventory)
        self.assertEqual(rows[('gpu_1x_pro_6000_blackwell', 'us-east-1')][2], 1)
        for count in (1, 2, 4, 8):
            row = rows[(f'gpu_{count}x_pro_6000_blackwell_low_storage',
                        'us-east-7')]
            self.assertEqual(row[1], 'RTXPRO6000')
            self.assertEqual(row[2], count)
        self.assertEqual(len(rows), 5)

    def test_a_base_restock_never_hides_the_low_storage_row(self):
        inventory = _inventory(
            **{
                'gpu_1x_pro_6000_blackwell_low_storage': _product(
                    name='gpu_1x_pro_6000_blackwell_low_storage',
                    storage_gb=350,
                    regions=('us-east-1', 'us-central-9')),
            })
        rows = list(fetch_massed.iter_rows(inventory))
        self.assertEqual({r[0] for r in rows},
                         {'gpu_1x_pro_6000_blackwell_low_storage'})
        self.assertEqual(len(rows), 2)


class TestZeroStockCrossCheck(unittest.TestCase):
    """verify_zero_stock: the honest-empty vs contradiction ruling."""

    def test_stocked_inventory_with_no_rows_refuses(self):
        # GPU capacity reported but no row renderable: NEVER write
        # "no capacity" from a contradictory fetch.
        with self.assertRaises(fetch_massed.MassedCatalogError):
            fetch_massed.verify_zero_stock(_inventory(), rows=[])

    def test_honest_zero_stock_passes(self):
        empty = _inventory(
            **{'gpu_1x_pro_6000_blackwell': _product(capacity=0, regions=())})
        fetch_massed.verify_zero_stock(empty, rows=[])

    def test_rows_present_never_refuses(self):
        rows = list(fetch_massed.iter_rows(_inventory()))
        self.assertTrue(rows)
        fetch_massed.verify_zero_stock(_inventory(), rows=rows)


class TestProvisionerLaunch(unittest.TestCase):
    """run_instances: the productName passthrough and the launch body."""

    def _config(self,
                instance_type='gpu_1x_pro_6000_blackwell',
                public_key='ssh-ed25519 AAAA real-material',
                disk_size=None):
        node_config = {'InstanceType': instance_type}
        if public_key is not None:
            node_config['PublicKey'] = public_key
        if disk_size is not None:
            node_config['DiskSize'] = disk_size
        record = mock.Mock()
        record.node_config = node_config
        return record

    def _launchable_client(self, inventory):
        client = mock.Mock()
        client.list_instances.return_value = []
        client.list_gpu_inventory.return_value = inventory
        client.ensure_ssh_key.return_value = 'urun-skypilot'
        client.default_image_id.return_value = 7
        client.launch_instance.return_value = 'uuid-1'
        client.wait_until_booted.return_value = {
            'uuid': 'uuid-1',
            'ip': '1.2.3.4',
            'os_booted': 1,
        }
        return client

    def _launch(self, client, instance_type, disk_size):
        with mock.patch.object(provision, '_client', return_value=client):
            return provision.run_instances(
                region='us-east-7',
                cluster_name='c',
                cluster_name_on_cloud='urun-massed-e2e',
                config=self._config(instance_type=instance_type,
                                    disk_size=disk_size),
            )

    def test_disk_within_product_storage_launches_the_low_storage_product(self):
        name = 'gpu_2x_pro_6000_blackwell_low_storage'
        client = self._launchable_client(
            {name: _product(name=name, storage_gb=700)})
        record = self._launch(client, name, 700)
        self.assertEqual(record.head_instance_id, 'uuid-1')
        client.launch_instance.assert_called_once_with(
            image_id=7,
            product_name=name,
            region_name='us-east-7',
            instance_name='urun-massed-e2e',
            ssh_key_names=['urun-skypilot'],
        )

    def test_disk_over_product_storage_refuses_before_any_side_effect(self):
        name = 'gpu_1x_pro_6000_blackwell_low_storage'
        client = self._launchable_client(
            {name: _product(name=name, storage_gb=350)})
        with self.assertRaisesRegex(utils.MassedError,
                                    r'disk_size=351GB exceeds .*350'):
            self._launch(client, name, 351)
        client.ensure_ssh_key.assert_not_called()
        client.launch_instance.assert_not_called()

    def test_unknown_product_storage_refuses(self):
        name = 'gpu_1x_pro_6000_blackwell_low_storage'
        for inventory in ({}, {name: _product(name=name, storage_gb=None)}):
            client = self._launchable_client(inventory)
            with self.assertRaisesRegex(utils.MassedError, 'cannot verify'):
                self._launch(client, name, 256)
            client.launch_instance.assert_not_called()

    def test_launch_passes_product_name_and_registered_ssh_key(self):
        client = mock.Mock()
        client.list_instances.return_value = []
        client.ensure_ssh_key.return_value = 'urun-skypilot'
        client.default_image_id.return_value = 7
        client.launch_instance.return_value = 'uuid-1'
        client.wait_until_booted.return_value = {
            'uuid': 'uuid-1',
            'ip': '1.2.3.4',
            'os_booted': 1,
        }
        with mock.patch.object(provision, '_client', return_value=client):
            record = provision.run_instances(
                region='us-east-1',
                cluster_name='c',
                cluster_name_on_cloud='urun-massed-e2e',
                config=self._config(),
            )
        self.assertEqual(record.head_instance_id, 'uuid-1')
        client.launch_instance.assert_called_once_with(
            image_id=7,
            product_name='gpu_1x_pro_6000_blackwell',
            region_name='us-east-1',
            instance_name='urun-massed-e2e',
            ssh_key_names=['urun-skypilot'],
        )

    def test_launch_refusal_logs_provider_code_in_failover_shape(self):
        # The provisioner's failure reaches the request log only at DEBUG,
        # and the user-facing summary is SkyPilot's generic "Failed to
        # acquire resources in all zones" — identical for a stockout, a
        # 401 and a 400. The refusal must surface Massed's own code at
        # WARNING in the GCP failover shape the runner already parses.
        client = self._launchable_client({})
        client.launch_instance.side_effect = utils.MassedError(
            'POST /instance/launch: HTTP 400: no-capacity: sold out',
            code='no-capacity')
        with self.assertLogs(provision.logger.name, 'WARNING') as logs:
            with self.assertRaises(utils.MassedError):
                self._launch(client, 'gpu_8x_pro_6000_blackwell', None)
        self.assertEqual(logs.output, [
            f'WARNING:{provision.logger.name}:Got return code '
            "'no_capacity' in us-east-7: 'POST /instance/launch: HTTP 400: "
            "no-capacity: sold out'"
        ])

    def test_codeless_refusal_logs_its_error_class(self):
        # A 401 carries no provider code; the class still names the
        # verdict, so a bad key never reads as an unexplained failure.
        client = self._launchable_client({})
        client.launch_instance.side_effect = utils.MassedAuthError(
            'POST /instance/launch: HTTP 401. Check MASSED_API_KEY')
        with self.assertLogs(provision.logger.name, 'WARNING') as logs:
            with self.assertRaises(utils.MassedAuthError):
                self._launch(client, 'gpu_8x_pro_6000_blackwell', None)
        self.assertIn("Got return code 'UNAUTHORIZED' in us-east-7: ",
                      logs.output[0])

    def test_missing_instance_type_refuses_before_any_api_call(self):
        client = mock.Mock()
        with mock.patch.object(provision, '_client', return_value=client):
            with self.assertRaises(utils.MassedError):
                provision.run_instances(
                    region='us-east-1',
                    cluster_name='c',
                    cluster_name_on_cloud='urun-massed-e2e',
                    config=self._config(instance_type=''),
                )
        client.launch_instance.assert_not_called()

    def test_placeholder_public_key_refuses(self):
        # The template's unsubstituted placeholder is TRUTHY: a bare
        # `if not public_key` would register a garbage key the box can
        # never answer (the Spheron trap).
        client = mock.Mock()
        with mock.patch.object(provision, '_client', return_value=client):
            with self.assertRaises(utils.MassedError):
                provision.run_instances(
                    region='us-east-1',
                    cluster_name='c',
                    cluster_name_on_cloud='urun-massed-e2e',
                    config=self._config(
                        public_key=provision._SSH_PUBLIC_KEY_PLACEHOLDER),
                )
        client.launch_instance.assert_not_called()


class TestGetInstancePayloadShapes(unittest.TestCase):
    """The single-instance GET's THREE payload shapes (measured live)."""

    def _client(self):
        from sky.adaptors import massed
        return massed.MassedClient('test-key')

    def test_list_shaped_payload_accepted(self):
        # claim-20 (2026-10-23): seconds after a clean launch the vendor
        # answered the SINGLE-instance GET with the LIST key. The entry
        # matching the uuid (or the sole entry) must read as the instance.
        c = self._client()
        row = {'uuid': 'u-1', 'os_booted': 1, 'ip': '1.2.3.4'}
        with mock.patch.object(c,
                               '_call',
                               return_value={'runningInstances': [row]}):
            self.assertEqual(c.get_instance('u-1'), row)

    def test_null_is_not_visible_yet(self):
        # claim-05 (2026-10-22): the materialization window answers
        # 200 with runningInstance: null — None, never a failure.
        c = self._client()
        with mock.patch.object(c,
                               '_call',
                               return_value={'runningInstance': None}):
            self.assertIsNone(c.get_instance('u-1'))

    def test_absent_field_raises_loud(self):
        # A payload with NEITHER key is garbage: fail loud, never poll.
        c = self._client()
        from sky.adaptors import massed as massed_mod
        with mock.patch.object(c, '_call', return_value={'other': 1}):
            with self.assertRaises(massed_mod.MassedError):
                c.get_instance('u-1')


if __name__ == '__main__':
    unittest.main()
