// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
// EXTRA-ARGS: --dump-raw-sem-ir --builtin-sem-ir
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/basics/raw_sem_ir/cpp_interop.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/basics/raw_sem_ir/cpp_interop.carbon

// --- header.h

struct X {
  X* _Nonnull p;
};

void f(X x = {}) {
}

X* _Nonnull global;

// --- import.carbon

import Cpp library "header.h";

fn G(x: Cpp.X) {
  Cpp.f();
  Cpp.f(x);
  Cpp.f(*Cpp.global);
}

// CHECK:STDOUT: ---
// CHECK:STDOUT: filename:        import.carbon
// CHECK:STDOUT: sem_ir:
// CHECK:STDOUT:   names:
// CHECK:STDOUT:     name0:           G
// CHECK:STDOUT:     name1:           x
// CHECK:STDOUT:     name2:           X
// CHECK:STDOUT:     name3:           f
// CHECK:STDOUT:     name4:           global
// CHECK:STDOUT:     name5:           p
// CHECK:STDOUT:     name6:           f__carbon_thunk
// CHECK:STDOUT:   import_irs:
// CHECK:STDOUT:     'import_ir(Local)': {decl_id: inst<none>, is_export: false, sem_ir: import.carbon}
// CHECK:STDOUT:     'import_ir(ApiForImpl)': {decl_id: inst<none>, is_export: false}
// CHECK:STDOUT:     'import_ir(Cpp)':  {decl_id: inst<none>, is_export: false}
// CHECK:STDOUT:   import_ir_insts:
// CHECK:STDOUT:     import_ir_inst0: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000000}
// CHECK:STDOUT:     import_ir_inst1: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000001}
// CHECK:STDOUT:     import_ir_inst2: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000002}
// CHECK:STDOUT:     import_ir_inst3: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000003}
// CHECK:STDOUT:     import_ir_inst4: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000004}
// CHECK:STDOUT:     import_ir_inst5: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000005}
// CHECK:STDOUT:     import_ir_inst6: {ir_id: import_ir(Cpp), clang_source_loc_id: clang_source_loc50000006}
// CHECK:STDOUT:   clang_decls:
// CHECK:STDOUT:     clang_decl50000000: {key: {decl: "namespace Main {\n}"}, inst_id: inst(Package), is_imported: false}
// CHECK:STDOUT:     clang_decl50000001: {key: {decl: "namespace Carbon {\n}"}, inst_id: inst(Package), is_imported: false}
// CHECK:STDOUT:     clang_decl50000002: {key: {decl: "<translation unit>"}, inst_id: inst50000010, is_imported: true}
// CHECK:STDOUT:     clang_decl50000003: {key: {decl: "struct X {}"}, inst_id: inst50000012, is_imported: true}
// CHECK:STDOUT:     clang_decl50000004: {key: {decl: "X * _Nonnull p"}, inst_id: inst50000023, is_imported: true}
// CHECK:STDOUT:     clang_decl50000005: {key: {decl: "void f(X x = {})", clang_decl_signature_id: clang_decl_signature50000000}, inst_id: inst5000002E, is_imported: true}
// CHECK:STDOUT:     clang_decl50000006: {key: {decl: "inline void f__carbon_thunk()", clang_decl_signature_id: clang_decl_signature50000000}, inst_id: inst50000031, is_imported: true}
// CHECK:STDOUT:     clang_decl50000007: {key: {decl: "void f(X x = {})", clang_decl_signature_id: clang_decl_signature50000001}, inst_id: inst5000003C, is_imported: true}
// CHECK:STDOUT:     clang_decl50000008: {key: {decl: "inline void f__carbon_thunk(X * _Nonnull x)", clang_decl_signature_id: clang_decl_signature50000001}, inst_id: inst50000046, is_imported: true}
// CHECK:STDOUT:     clang_decl50000009: {key: {decl: "X * _Nonnull global"}, inst_id: inst50000051, var_storage_inst_id: inst50000053, is_imported: true}
// CHECK:STDOUT:   clang_decl_signatures:
// CHECK:STDOUT:     clang_decl_signature50000000: {kind: normal, num_params: 0}
// CHECK:STDOUT:     clang_decl_signature50000001: {kind: normal, num_params: 1, modes: [value]}
// CHECK:STDOUT:   name_scopes:
// CHECK:STDOUT:     name_scope0:     {inst: inst(Package), parent_scope: name_scope<none>, has_error: false, extended_scopes: [], names: {name(Cpp): inst50000010, name0: inst5000001D}}
// CHECK:STDOUT:     name_scope50000001: {inst: inst50000010, parent_scope: name_scope0, has_error: false, extended_scopes: [], names: {name2: inst50000012, name3: inst5000002B, name4: inst50000053}}
// CHECK:STDOUT:     name_scope50000002: {inst: inst50000012, parent_scope: name_scope50000001, has_error: false, extended_scopes: [], names: {}}
// CHECK:STDOUT:   entity_names:
// CHECK:STDOUT:     entity_name50000000: {name: name1, parent_scope: name_scope<none>, index: -1, is_template: 0, is_unused: 0, form: inst<none>, type: inst50000014}
// CHECK:STDOUT:     entity_name50000001: {name: name1, parent_scope: name_scope<none>, index: -1, is_template: 0, is_unused: 0, form: inst<none>, type: inst<none>}
// CHECK:STDOUT:     entity_name50000002: {name: name1, parent_scope: name_scope<none>, index: -1, is_template: 0, is_unused: 0, form: inst<none>, type: inst<none>}
// CHECK:STDOUT:     entity_name50000003: {name: name4, parent_scope: name_scope50000001, index: -1, is_template: 0, is_unused: 0, form: inst<none>, type: inst<none>}
// CHECK:STDOUT:   functions:
// CHECK:STDOUT:     function50000000: {name: name0, parent_scope: name_scope0, call_param_patterns_id: inst_block50000008, call_params_id: inst_block50000009, body: [inst_block5000000C]}
// CHECK:STDOUT:     function50000001: {name: name3, parent_scope: name_scope50000001, call_param_patterns_id: inst_block_empty, call_params_id: inst_block_empty, cpp_thunk_decl: inst50000031}
// CHECK:STDOUT:     function50000002: {name: name6, parent_scope: name_scope50000001, call_param_patterns_id: inst_block_empty, call_params_id: inst_block_empty, cpp_thunk: thunk50000000}
// CHECK:STDOUT:     function50000003: {name: name3, parent_scope: name_scope50000001, call_param_patterns_id: inst_block50000011, call_params_id: inst_block50000012, cpp_thunk_decl: inst50000046}
// CHECK:STDOUT:     function50000004: {name: name6, parent_scope: name_scope50000001, call_param_patterns_id: inst_block50000017, call_params_id: inst_block50000018, cpp_thunk: thunk50000001}
// CHECK:STDOUT:   classes:
// CHECK:STDOUT:     class50000000:   {name: name2, parent_scope: name_scope50000001, self_type_id: type(inst50000013), inheritance_kind: Base, is_dynamic: 0, scope_id: name_scope50000002, body_block_id: inst_block5000000E, adapt_id: inst<none>, base_id: inst<none>, complete_type_witness_id: inst50000026, vtable_decl_id: inst<none>}
// CHECK:STDOUT:   interfaces:      {}
// CHECK:STDOUT:   associated_constants: {}
// CHECK:STDOUT:   impls:           {}
// CHECK:STDOUT:   generics:        {}
// CHECK:STDOUT:   specifics:       {}
// CHECK:STDOUT:   specific_interfaces: {}
// CHECK:STDOUT:   struct_type_fields:
// CHECK:STDOUT:     struct_type_fields_empty: {}
// CHECK:STDOUT:     struct_type_fields50000001:
// CHECK:STDOUT:       0:               {name_id: name5, type_inst_id: inst50000021}
// CHECK:STDOUT:     struct_type_fields50000002:
// CHECK:STDOUT:       0:               {name_id: name5, type_inst_id: inst50000021}
// CHECK:STDOUT:   types:
// CHECK:STDOUT:     'type(TypeType)':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(TypeType)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst(FormType))':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst(FormType))}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(Error)':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(Error)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst(InstType))':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst(InstType))}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst(AutoType))':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst(InstType))}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst(NamespaceType))':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst(NamespaceType))}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst5000001E)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst5000001F)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst50000021)':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst50000021)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            8
// CHECK:STDOUT:         alignment:       8
// CHECK:STDOUT:     'type(inst(WitnessType))':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst(WitnessType))}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst50000028)':
// CHECK:STDOUT:       value_repr:      {kind: copy, type: type(inst50000028)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            8
// CHECK:STDOUT:         alignment:       8
// CHECK:STDOUT:     'type(inst50000025)':
// CHECK:STDOUT:       value_repr:      {kind: pointer, type: type(inst50000028)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            8
// CHECK:STDOUT:         alignment:       8
// CHECK:STDOUT:     'type(inst50000013)':
// CHECK:STDOUT:       value_repr:      {kind: pointer, type: type(inst50000028)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            8
// CHECK:STDOUT:         alignment:       8
// CHECK:STDOUT:     'type(inst5000002A)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst5000002F)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst50000032)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst5000003D)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:     'type(inst50000047)':
// CHECK:STDOUT:       value_repr:      {kind: none, type: type(inst5000001F)}
// CHECK:STDOUT:       object_layout:
// CHECK:STDOUT:         size:            0
// CHECK:STDOUT:         alignment:       1
// CHECK:STDOUT:   expr_regions:
// CHECK:STDOUT:     region50000000:  { result_id: inst50000014, block_ids: {inst_block50000006}}
// CHECK:STDOUT:     region50000001:  { result_id: inst50000021, block_ids: {inst_block5000000D}}
// CHECK:STDOUT:     region50000002:  { result_id: inst50000012, block_ids: {inst_block5000000F}}
// CHECK:STDOUT:     region50000003:  { result_id: inst50000021, block_ids: {inst_block50000015}}
// CHECK:STDOUT:   declared_facet_types:
// CHECK:STDOUT:     'declared_facet_type(Empty)': {}
// CHECK:STDOUT:   insts:
// CHECK:STDOUT:     'inst(TypeType)':  {kind: FacetType, arg0: declared_facet_type(Empty), type: type(TypeType)}
// CHECK:STDOUT:     'inst(AutoType)':  {kind: AutoType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(BoolType)':  {kind: BoolType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(BoundMethodType)': {kind: BoundMethodType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(CharLiteralType)': {kind: CharLiteralType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(ErrorInst)': {kind: ErrorInst, type: type(Error)}
// CHECK:STDOUT:     'inst(FloatLiteralType)': {kind: FloatLiteralType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(FormType)':  {kind: FormType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(InstType)':  {kind: InstType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(IntLiteralType)': {kind: IntLiteralType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(NamespaceType)': {kind: NamespaceType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(SpecificFunctionType)': {kind: SpecificFunctionType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(VtableType)': {kind: VtableType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(WitnessType)': {kind: WitnessType, type: type(TypeType)}
// CHECK:STDOUT:     'inst(Package)':   {kind: Namespace, arg0: name_scope0, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst5000000F:    {kind: ImportCppDecl}
// CHECK:STDOUT:     inst50000010:    {kind: Namespace, arg0: name_scope50000001, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst50000011:    {kind: NameRef, arg0: name(Cpp), arg1: inst50000010, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst50000012:    {kind: ClassDecl, arg0: class50000000, arg1: inst_block<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst50000013:    {kind: ClassType, arg0: class50000000, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst50000014:    {kind: NameRef, arg0: name2, arg1: inst50000012, type: type(TypeType)}
// CHECK:STDOUT:     inst50000015:    {kind: PatternType, arg0: inst50000013, type: type(TypeType)}
// CHECK:STDOUT:     inst50000016:    {kind: ValueParamPattern, arg0: name1, type: type(inst50000015)}
// CHECK:STDOUT:     inst50000017:    {kind: ValueParamPattern, arg0: name1, type: type(inst50000015)}
// CHECK:STDOUT:     inst50000018:    {kind: WrapperBindingPattern, arg0: entity_name50000000, arg1: inst50000016, type: type(inst50000015)}
// CHECK:STDOUT:     inst50000019:    {kind: WrapperBindingPattern, arg0: entity_name50000000, arg1: inst50000017, type: type(inst50000015)}
// CHECK:STDOUT:     inst5000001A:    {kind: WrapperBinding, arg0: entity_name50000000, arg1: inst5000001B, type: type(inst50000013)}
// CHECK:STDOUT:     inst5000001B:    {kind: ValueParam, arg0: call_param0, arg1: name1, type: type(inst50000013)}
// CHECK:STDOUT:     inst5000001C:    {kind: SpliceBlock, arg0: inst_block50000006, arg1: inst50000014, type: type(TypeType)}
// CHECK:STDOUT:     inst5000001D:    {kind: FunctionDecl, arg0: function50000000, arg1: inst_block5000000B, type: type(inst5000001E)}
// CHECK:STDOUT:     inst5000001E:    {kind: FunctionType, arg0: function50000000, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst5000001F:    {kind: TupleType, arg0: inst_block_empty, type: type(TypeType)}
// CHECK:STDOUT:     inst50000020:    {kind: StructValue, arg0: inst_block_empty, type: type(inst5000001E)}
// CHECK:STDOUT:     inst50000021:    {kind: PointerType, arg0: inst50000013, type: type(TypeType)}
// CHECK:STDOUT:     inst50000022:    {kind: UnboundElementType, arg0: inst50000013, arg1: inst50000021, type: type(TypeType)}
// CHECK:STDOUT:     inst50000023:    {kind: FieldDecl, arg0: field50000000, arg1: region50000001, type: type(inst50000022)}
// CHECK:STDOUT:     inst50000024:    {kind: CustomLayoutType, arg0: struct_type_fields50000001, arg1: custom_layout50000001, type: type(TypeType)}
// CHECK:STDOUT:     inst50000025:    {kind: CustomLayoutType, arg0: struct_type_fields50000002, arg1: custom_layout50000001, type: type(TypeType)}
// CHECK:STDOUT:     inst50000026:    {kind: CompleteTypeWitness, arg0: inst50000024, type: type(inst(WitnessType))}
// CHECK:STDOUT:     inst50000027:    {kind: CompleteTypeWitness, arg0: inst50000025, type: type(inst(WitnessType))}
// CHECK:STDOUT:     inst50000028:    {kind: PointerType, arg0: inst50000025, type: type(TypeType)}
// CHECK:STDOUT:     inst50000029:    {kind: NameRef, arg0: name(Cpp), arg1: inst50000010, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst5000002A:    {kind: CppOverloadSetType, arg0: cpp_overload_set50000000, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst5000002B:    {kind: CppOverloadSetValue, arg0: cpp_overload_set50000000, type: type(inst5000002A)}
// CHECK:STDOUT:     inst5000002C:    {kind: CppOverloadSetValue, arg0: cpp_overload_set50000000, type: type(inst5000002A)}
// CHECK:STDOUT:     inst5000002D:    {kind: NameRef, arg0: name3, arg1: inst5000002B, type: type(inst5000002A)}
// CHECK:STDOUT:     inst5000002E:    {kind: FunctionDecl, arg0: function50000001, arg1: inst_block_empty, type: type(inst5000002F)}
// CHECK:STDOUT:     inst5000002F:    {kind: FunctionType, arg0: function50000001, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst50000030:    {kind: StructValue, arg0: inst_block_empty, type: type(inst5000002F)}
// CHECK:STDOUT:     inst50000031:    {kind: FunctionDecl, arg0: function50000002, arg1: inst_block_empty, type: type(inst50000032)}
// CHECK:STDOUT:     inst50000032:    {kind: FunctionType, arg0: function50000002, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst50000033:    {kind: StructValue, arg0: inst_block_empty, type: type(inst50000032)}
// CHECK:STDOUT:     inst50000034:    {kind: Call, arg0: inst50000031, arg1: inst_block_empty, type: type(inst5000001F)}
// CHECK:STDOUT:     inst50000035:    {kind: NameRef, arg0: name(Cpp), arg1: inst50000010, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst50000036:    {kind: NameRef, arg0: name3, arg1: inst5000002B, type: type(inst5000002A)}
// CHECK:STDOUT:     inst50000037:    {kind: NameRef, arg0: name1, arg1: inst5000001A, type: type(inst50000013)}
// CHECK:STDOUT:     inst50000038:    {kind: ValueParamPattern, arg0: name1, type: type(inst50000015)}
// CHECK:STDOUT:     inst50000039:    {kind: WrapperBindingPattern, arg0: entity_name50000001, arg1: inst50000038, type: type(inst50000015)}
// CHECK:STDOUT:     inst5000003A:    {kind: WrapperBinding, arg0: entity_name50000001, arg1: inst5000003B, type: type(inst50000013)}
// CHECK:STDOUT:     inst5000003B:    {kind: ValueParam, arg0: call_param0, arg1: name1, type: type(inst50000013)}
// CHECK:STDOUT:     inst5000003C:    {kind: FunctionDecl, arg0: function50000003, arg1: inst_block50000014, type: type(inst5000003D)}
// CHECK:STDOUT:     inst5000003D:    {kind: FunctionType, arg0: function50000003, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst5000003E:    {kind: StructValue, arg0: inst_block_empty, type: type(inst5000003D)}
// CHECK:STDOUT:     inst5000003F:    {kind: PatternType, arg0: inst50000021, type: type(TypeType)}
// CHECK:STDOUT:     inst50000040:    {kind: ValueParamPattern, arg0: name1, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000041:    {kind: ValueParamPattern, arg0: name1, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000042:    {kind: WrapperBindingPattern, arg0: entity_name50000002, arg1: inst50000040, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000043:    {kind: WrapperBindingPattern, arg0: entity_name50000000, arg1: inst50000041, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000044:    {kind: WrapperBinding, arg0: entity_name50000002, arg1: inst50000045, type: type(inst50000021)}
// CHECK:STDOUT:     inst50000045:    {kind: ValueParam, arg0: call_param0, arg1: name1, type: type(inst50000021)}
// CHECK:STDOUT:     inst50000046:    {kind: FunctionDecl, arg0: function50000004, arg1: inst_block5000001A, type: type(inst50000047)}
// CHECK:STDOUT:     inst50000047:    {kind: FunctionType, arg0: function50000004, arg1: specific<none>, type: type(TypeType)}
// CHECK:STDOUT:     inst50000048:    {kind: StructValue, arg0: inst_block_empty, type: type(inst50000047)}
// CHECK:STDOUT:     inst50000049:    {kind: ValueAsRef, arg0: inst50000037, type: type(inst50000013)}
// CHECK:STDOUT:     inst5000004A:    {kind: AddrOf, arg0: inst50000049, type: type(inst50000021)}
// CHECK:STDOUT:     inst5000004B:    {kind: Call, arg0: inst50000046, arg1: inst_block5000001C, type: type(inst5000001F)}
// CHECK:STDOUT:     inst5000004C:    {kind: NameRef, arg0: name(Cpp), arg1: inst50000010, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst5000004D:    {kind: NameRef, arg0: name3, arg1: inst5000002B, type: type(inst5000002A)}
// CHECK:STDOUT:     inst5000004E:    {kind: NameRef, arg0: name(Cpp), arg1: inst50000010, type: type(inst(NamespaceType))}
// CHECK:STDOUT:     inst5000004F:    {kind: RefBindingPattern, arg0: entity_name50000003, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000050:    {kind: RefBindingPattern, arg0: entity_name50000003, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000051:    {kind: VarPattern, arg0: inst5000004F, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000052:    {kind: VarPattern, arg0: inst50000050, type: type(inst5000003F)}
// CHECK:STDOUT:     inst50000053:    {kind: VarStorage, arg0: inst50000051, type: type(inst50000021)}
// CHECK:STDOUT:     inst50000054:    {kind: NameRef, arg0: name4, arg1: inst50000053, type: type(inst50000021)}
// CHECK:STDOUT:     inst50000055:    {kind: AcquireValue, arg0: inst50000054, type: type(inst50000021)}
// CHECK:STDOUT:     inst50000056:    {kind: Deref, arg0: inst50000055, type: type(inst50000013)}
// CHECK:STDOUT:     inst50000057:    {kind: AcquireValue, arg0: inst50000056, type: type(inst50000013)}
// CHECK:STDOUT:     inst50000058:    {kind: ValueAsRef, arg0: inst50000057, type: type(inst50000013)}
// CHECK:STDOUT:     inst50000059:    {kind: AddrOf, arg0: inst50000058, type: type(inst50000021)}
// CHECK:STDOUT:     inst5000005A:    {kind: Call, arg0: inst50000046, arg1: inst_block5000001E, type: type(inst5000001F)}
// CHECK:STDOUT:     inst5000005B:    {kind: Return}
// CHECK:STDOUT:   bundles:         {}
// CHECK:STDOUT:   constant_values:
// CHECK:STDOUT:     values:
// CHECK:STDOUT:       'inst(TypeType)':  concrete_constant(inst(TypeType))
// CHECK:STDOUT:       'inst(AutoType)':  concrete_constant(inst(AutoType))
// CHECK:STDOUT:       'inst(BoolType)':  concrete_constant(inst(BoolType))
// CHECK:STDOUT:       'inst(BoundMethodType)': concrete_constant(inst(BoundMethodType))
// CHECK:STDOUT:       'inst(CharLiteralType)': concrete_constant(inst(CharLiteralType))
// CHECK:STDOUT:       'inst(ErrorInst)': concrete_constant(inst(ErrorInst))
// CHECK:STDOUT:       'inst(FloatLiteralType)': concrete_constant(inst(FloatLiteralType))
// CHECK:STDOUT:       'inst(FormType)':  concrete_constant(inst(FormType))
// CHECK:STDOUT:       'inst(InstType)':  concrete_constant(inst(InstType))
// CHECK:STDOUT:       'inst(IntLiteralType)': concrete_constant(inst(IntLiteralType))
// CHECK:STDOUT:       'inst(NamespaceType)': concrete_constant(inst(NamespaceType))
// CHECK:STDOUT:       'inst(SpecificFunctionType)': concrete_constant(inst(SpecificFunctionType))
// CHECK:STDOUT:       'inst(VtableType)': concrete_constant(inst(VtableType))
// CHECK:STDOUT:       'inst(WitnessType)': concrete_constant(inst(WitnessType))
// CHECK:STDOUT:       'inst(Package)':   concrete_constant(inst(Package))
// CHECK:STDOUT:       inst50000010:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst50000011:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst50000012:    concrete_constant(inst50000013)
// CHECK:STDOUT:       inst50000013:    concrete_constant(inst50000013)
// CHECK:STDOUT:       inst50000014:    concrete_constant(inst50000013)
// CHECK:STDOUT:       inst50000015:    concrete_constant(inst50000015)
// CHECK:STDOUT:       inst50000016:    concrete_constant(inst50000017)
// CHECK:STDOUT:       inst50000017:    concrete_constant(inst50000017)
// CHECK:STDOUT:       inst50000018:    concrete_constant(inst50000019)
// CHECK:STDOUT:       inst50000019:    concrete_constant(inst50000019)
// CHECK:STDOUT:       inst5000001C:    concrete_constant(inst50000013)
// CHECK:STDOUT:       inst5000001D:    concrete_constant(inst50000020)
// CHECK:STDOUT:       inst5000001E:    concrete_constant(inst5000001E)
// CHECK:STDOUT:       inst5000001F:    concrete_constant(inst5000001F)
// CHECK:STDOUT:       inst50000020:    concrete_constant(inst50000020)
// CHECK:STDOUT:       inst50000021:    concrete_constant(inst50000021)
// CHECK:STDOUT:       inst50000022:    concrete_constant(inst50000022)
// CHECK:STDOUT:       inst50000023:    concrete_constant(inst50000023)
// CHECK:STDOUT:       inst50000024:    concrete_constant(inst50000025)
// CHECK:STDOUT:       inst50000025:    concrete_constant(inst50000025)
// CHECK:STDOUT:       inst50000026:    concrete_constant(inst50000027)
// CHECK:STDOUT:       inst50000027:    concrete_constant(inst50000027)
// CHECK:STDOUT:       inst50000028:    concrete_constant(inst50000028)
// CHECK:STDOUT:       inst50000029:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst5000002A:    concrete_constant(inst5000002A)
// CHECK:STDOUT:       inst5000002B:    concrete_constant(inst5000002C)
// CHECK:STDOUT:       inst5000002C:    concrete_constant(inst5000002C)
// CHECK:STDOUT:       inst5000002D:    concrete_constant(inst5000002C)
// CHECK:STDOUT:       inst5000002E:    concrete_constant(inst50000030)
// CHECK:STDOUT:       inst5000002F:    concrete_constant(inst5000002F)
// CHECK:STDOUT:       inst50000030:    concrete_constant(inst50000030)
// CHECK:STDOUT:       inst50000031:    concrete_constant(inst50000033)
// CHECK:STDOUT:       inst50000032:    concrete_constant(inst50000032)
// CHECK:STDOUT:       inst50000033:    concrete_constant(inst50000033)
// CHECK:STDOUT:       inst50000035:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst50000036:    concrete_constant(inst5000002C)
// CHECK:STDOUT:       inst50000038:    concrete_constant(inst50000017)
// CHECK:STDOUT:       inst50000039:    concrete_constant(inst50000019)
// CHECK:STDOUT:       inst5000003C:    concrete_constant(inst5000003E)
// CHECK:STDOUT:       inst5000003D:    concrete_constant(inst5000003D)
// CHECK:STDOUT:       inst5000003E:    concrete_constant(inst5000003E)
// CHECK:STDOUT:       inst5000003F:    concrete_constant(inst5000003F)
// CHECK:STDOUT:       inst50000040:    concrete_constant(inst50000041)
// CHECK:STDOUT:       inst50000041:    concrete_constant(inst50000041)
// CHECK:STDOUT:       inst50000042:    concrete_constant(inst50000043)
// CHECK:STDOUT:       inst50000043:    concrete_constant(inst50000043)
// CHECK:STDOUT:       inst50000046:    concrete_constant(inst50000048)
// CHECK:STDOUT:       inst50000047:    concrete_constant(inst50000047)
// CHECK:STDOUT:       inst50000048:    concrete_constant(inst50000048)
// CHECK:STDOUT:       inst5000004C:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst5000004D:    concrete_constant(inst5000002C)
// CHECK:STDOUT:       inst5000004E:    concrete_constant(inst50000010)
// CHECK:STDOUT:       inst5000004F:    concrete_constant(inst50000050)
// CHECK:STDOUT:       inst50000050:    concrete_constant(inst50000050)
// CHECK:STDOUT:       inst50000051:    concrete_constant(inst50000052)
// CHECK:STDOUT:       inst50000052:    concrete_constant(inst50000052)
// CHECK:STDOUT:       inst50000053:    concrete_constant(inst50000053)
// CHECK:STDOUT:       inst50000054:    concrete_constant(inst50000053)
// CHECK:STDOUT:     symbolic_constants: {}
// CHECK:STDOUT:   inst_blocks:
// CHECK:STDOUT:     inst_block_empty: {}
// CHECK:STDOUT:     exports:
// CHECK:STDOUT:       0:               inst5000001D
// CHECK:STDOUT:     generated:       {}
// CHECK:STDOUT:     imports:
// CHECK:STDOUT:       0:               inst50000010
// CHECK:STDOUT:       1:               inst50000012
// CHECK:STDOUT:       2:               inst5000002B
// CHECK:STDOUT:       3:               inst5000002E
// CHECK:STDOUT:       4:               inst50000031
// CHECK:STDOUT:       5:               inst5000003C
// CHECK:STDOUT:       6:               inst50000046
// CHECK:STDOUT:       7:               inst5000004F
// CHECK:STDOUT:       8:               inst50000051
// CHECK:STDOUT:       9:               inst50000053
// CHECK:STDOUT:     global_init:     {}
// CHECK:STDOUT:     extra_global_variables: {}
// CHECK:STDOUT:     inst_block50000006:
// CHECK:STDOUT:       0:               inst50000011
// CHECK:STDOUT:       1:               inst50000014
// CHECK:STDOUT:     inst_block50000007:
// CHECK:STDOUT:       0:               inst50000018
// CHECK:STDOUT:     inst_block50000008:
// CHECK:STDOUT:       0:               inst50000016
// CHECK:STDOUT:     inst_block50000009:
// CHECK:STDOUT:       0:               inst5000001B
// CHECK:STDOUT:     inst_block5000000A:
// CHECK:STDOUT:       0:               inst50000016
// CHECK:STDOUT:       1:               inst50000018
// CHECK:STDOUT:     inst_block5000000B:
// CHECK:STDOUT:       0:               inst5000001B
// CHECK:STDOUT:       1:               inst5000001C
// CHECK:STDOUT:       2:               inst5000001A
// CHECK:STDOUT:     inst_block5000000C:
// CHECK:STDOUT:       0:               inst50000029
// CHECK:STDOUT:       1:               inst5000002D
// CHECK:STDOUT:       2:               inst50000034
// CHECK:STDOUT:       3:               inst50000035
// CHECK:STDOUT:       4:               inst50000036
// CHECK:STDOUT:       5:               inst50000037
// CHECK:STDOUT:       6:               inst50000049
// CHECK:STDOUT:       7:               inst5000004A
// CHECK:STDOUT:       8:               inst5000004B
// CHECK:STDOUT:       9:               inst5000004C
// CHECK:STDOUT:       10:              inst5000004D
// CHECK:STDOUT:       11:              inst5000004E
// CHECK:STDOUT:       12:              inst50000054
// CHECK:STDOUT:       13:              inst50000055
// CHECK:STDOUT:       14:              inst50000056
// CHECK:STDOUT:       15:              inst50000057
// CHECK:STDOUT:       16:              inst50000058
// CHECK:STDOUT:       17:              inst50000059
// CHECK:STDOUT:       18:              inst5000005A
// CHECK:STDOUT:       19:              inst5000005B
// CHECK:STDOUT:     inst_block5000000D: {}
// CHECK:STDOUT:     inst_block5000000E:
// CHECK:STDOUT:       0:               inst50000023
// CHECK:STDOUT:       1:               inst50000024
// CHECK:STDOUT:       2:               inst50000026
// CHECK:STDOUT:     inst_block5000000F: {}
// CHECK:STDOUT:     inst_block50000010:
// CHECK:STDOUT:       0:               inst50000039
// CHECK:STDOUT:     inst_block50000011:
// CHECK:STDOUT:       0:               inst50000038
// CHECK:STDOUT:     inst_block50000012:
// CHECK:STDOUT:       0:               inst5000003B
// CHECK:STDOUT:     inst_block50000013:
// CHECK:STDOUT:       0:               inst50000038
// CHECK:STDOUT:       1:               inst50000039
// CHECK:STDOUT:     inst_block50000014:
// CHECK:STDOUT:       0:               inst5000003B
// CHECK:STDOUT:       1:               inst5000003A
// CHECK:STDOUT:     inst_block50000015: {}
// CHECK:STDOUT:     inst_block50000016:
// CHECK:STDOUT:       0:               inst50000042
// CHECK:STDOUT:     inst_block50000017:
// CHECK:STDOUT:       0:               inst50000040
// CHECK:STDOUT:     inst_block50000018:
// CHECK:STDOUT:       0:               inst50000045
// CHECK:STDOUT:     inst_block50000019:
// CHECK:STDOUT:       0:               inst50000040
// CHECK:STDOUT:       1:               inst50000042
// CHECK:STDOUT:     inst_block5000001A:
// CHECK:STDOUT:       0:               inst50000045
// CHECK:STDOUT:       1:               inst50000044
// CHECK:STDOUT:     inst_block5000001B:
// CHECK:STDOUT:       0:               inst50000037
// CHECK:STDOUT:     inst_block5000001C:
// CHECK:STDOUT:       0:               inst5000004A
// CHECK:STDOUT:     inst_block5000001D:
// CHECK:STDOUT:       0:               inst50000057
// CHECK:STDOUT:     inst_block5000001E:
// CHECK:STDOUT:       0:               inst50000059
// CHECK:STDOUT:     inst_block5000001F:
// CHECK:STDOUT:       0:               inst(Package)
// CHECK:STDOUT:       1:               inst5000000F
// CHECK:STDOUT:       2:               inst5000001D
// CHECK:STDOUT:   value_stores:
// CHECK:STDOUT:     shared_values:
// CHECK:STDOUT:       ints:            {}
// CHECK:STDOUT:       reals:           {}
// CHECK:STDOUT:       floats:          {}
// CHECK:STDOUT:       identifiers:
// CHECK:STDOUT:         identifier0:     G
// CHECK:STDOUT:         identifier1:     x
// CHECK:STDOUT:         identifier2:     X
// CHECK:STDOUT:         identifier3:     f
// CHECK:STDOUT:         identifier4:     global
// CHECK:STDOUT:         identifier5:     p
// CHECK:STDOUT:         identifier6:     f__carbon_thunk
// CHECK:STDOUT:       strings:
// CHECK:STDOUT:         string0:         header.h
// CHECK:STDOUT: ...
